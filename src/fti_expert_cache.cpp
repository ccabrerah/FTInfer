#include "fti_expert_cache.h"

#include <algorithm>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <thread>
#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif
#include "fti_platform.h"

namespace fti {

namespace {
inline uint64_t xorshift(uint64_t & s) {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s;
}

// The diagnostic read-backs (check_swap, tier_check) compare against the file through positioned
// reads, so the fd must not move a shared file offset: pread on POSIX, and on Windows a
// CreateFileW handle read with an OVERLAPPED offset (atomic the same way). The handle rides in
// the int slot through intptr_t.
#ifdef _WIN32
#include <windows.h>
int open_ro(const char * path) {
    int n = MultiByteToWideChar(CP_UTF8, 0, path, -1, nullptr, 0);
    std::wstring w((size_t) n, 0);
    MultiByteToWideChar(CP_UTF8, 0, path, -1, w.data(), n);
    HANDLE h = CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    return (int) (intptr_t) h;
}
ssize_t pread(int fd, void * buf, size_t n, off_t off) {
    OVERLAPPED ov = {};
    ov.Offset = (DWORD) off; ov.OffsetHigh = (DWORD) (off >> 32);
    DWORD got = 0;
    if (!ReadFile((HANDLE) (intptr_t) fd, buf, (DWORD) n, &got, &ov)) return -1;
    return (ssize_t) got;
}
void close_fd(int fd) { CloseHandle((HANDLE) (intptr_t) fd); }
#else
int open_ro(const char * path) { return ::open(path, O_RDONLY); }
ssize_t pread(int fd, void * buf, size_t n, off_t off) { return ::pread(fd, buf, n, off); }
void close_fd(int fd) { ::close(fd); }
#endif
constexpr uint16_t SLOT_EMPTY = 0xFFFF;

// Every VRAM tier allocation goes through here. The sizing below backs off until an
// allocation fits, and lend_end() takes the dynamic part back after a prefill only if it
// fits: both read a failed allocation as "the device is full". On Windows the NVIDIA
// driver's default CUDA sysmem fallback policy does not fail it -- an allocation past the
// free VRAM is placed in shared system memory, and every expert in it is then read by the
// GPU across PCIe, a tier slower than the RAM tier it was meant to beat, with nothing in
// the log. So on Windows an allocation the device's free memory cannot hold is refused
// here, and the back-off behaves as it does on Linux. The slack covers the driver's
// allocation granularity.
ggml_backend_buffer_t alloc_vram(ggml_backend_buffer_type_t buft, size_t bytes) {
#ifdef _WIN32
    if (ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft)) {
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(dev, &free, &total);
        if (total && bytes + (64ull << 20) > free) return nullptr;
    }
#endif
    return ggml_backend_buft_alloc_buffer(buft, bytes);
}
} // namespace

bool expert_cache::init(const model_index * hot, const model_index * cold,
                        const config & cfg, std::string & err) {
    shutdown();
    hot_  = hot;
    cold_ = cfg.use_cold_tier ? cold : nullptr;
    cfg_  = cfg;

    if (!io_hot_.init(hot->shard_paths(), cfg.queue_depth, io_direct_requested(), err, cfg.io_backend)) return false;
    {
        // The prefetch reads either file: hot shards first, the cold ones after.
        std::vector<std::string> pfp = hot->shard_paths();
        n_hot_shards_ = (uint32_t) pfp.size();
        if (cold_) for (const auto & p : cold_->shard_paths()) pfp.push_back(p);
        if (!io_pf_.init(pfp, cfg.queue_depth, io_direct_requested(), err, cfg.io_backend)) return false;
    }
    if (cold_ && !io_cold_.init(cold_->shard_paths(), cfg.queue_depth, io_direct_requested(), err, cfg.io_backend)) {
        fprintf(stderr, "[fti] cold tier disabled: %s\n", err.c_str());
        cold_ = nullptr;
        err.clear();
    }

    const uint32_t n_layer = hot->hp().n_layer;
    blk_.resize(n_layer);

    // Work out each layer's slot layout, and check the assumption the O_DIRECT
    // path relies on: an expert slice is a whole number of 512-byte blocks, so
    // the read-around padding is constant per (layer, part) rather than
    // per-expert.

    for (uint32_t il = 0; il < n_layer; il++) {
        layer_pool & lp = blk_[il];
        uint32_t off = 0;
        for (int q = 0; q < EXPERT_NPARTS; q++) {
            const byte_range r0 = hot->expert_range(il, 0, (expert_part) q);
            const byte_range r1 = hot->expert_range(il, 1, (expert_part) q);
            if (!r0.valid()) { err = "missing expert tensor on layer " + std::to_string(il); return false; }
            if (r1.valid() && ((r1.offset - r0.offset) % dio_align()) != 0) {
                err = "expert slice stride is not " + std::to_string(dio_align()) + "-byte aligned on layer " + std::to_string(il) +
                      "; the direct I/O layout cannot be used";
                return false;
            }
            const tensor_ref * t = hot->find("blk." + std::to_string(il) + "." +
                (q == EXPERT_GATE ? "ffn_gate_exps.weight" : q == EXPERT_UP ? "ffn_up_exps.weight" : "ffn_down_exps.weight"));
            lp.part_type[q]  = t ? t->type : GGML_TYPE_F32;
            lp.part_off[q]   = off;
            lp.part_pay[q]   = io_hot_.payload_offset(r0.offset);
            lp.part_bytes[q] = r0.nbytes;
            if (cold_) {
                const byte_range cr = cold_->expert_range(il, 0, (expert_part) q);
                const tensor_ref * ct = cold_->find("blk." + std::to_string(il) + "." +
                    (q == EXPERT_GATE ? "ffn_gate_exps.weight" : q == EXPERT_UP ? "ffn_up_exps.weight" : "ffn_down_exps.weight"));
                lp.cold_type[q] = ct ? ct->type : lp.part_type[q];
                lp.cold_pay[q]  = io_cold_.payload_offset(cr.offset);
                if (il == 0 && getenv("FTI_COLD_DEBUG"))
                    fprintf(stderr, "[cold-debug] layer 0 part %d: hot off %llu pay %u type %d | cold off %llu pad %u pay %u type %d (ct %s) nbytes %u/%u\n",
                            q, (unsigned long long) r0.offset, lp.part_pay[q], (int) lp.part_type[q],
                            (unsigned long long) cr.offset, (unsigned) (cr.offset % dio_align()), lp.cold_pay[q], (int) lp.cold_type[q], ct ? "found" : "MISSING",
                            cr.nbytes, r0.nbytes);
            }
            // A slot holds a block from either file: size it for the larger.
            size_t part_slot = dio_padded_size(r0.offset, r0.nbytes);
            if (cold_) part_slot = std::max(part_slot, (size_t) dio_padded_size(cold_->expert_range(il, 0, (expert_part) q).offset,
                                                                                 cold_->expert_range(il, 0, (expert_part) q).nbytes));
            off += part_slot;
        }
        lp.block_bytes = off;
    }

    // Never take more RAM than the kernel says it can spare. On a 30 GB box
    // sitting behind 30 GB of zram, over-committing here does not fail the
    // allocation -- it OOMs the machine.
    const size_t ram_budget = clamp_to_available(cfg.ram_bytes, cfg.ram_frac, cfg.ram_headroom);
    if (ram_budget < (1ull << 30)) {
        err = "less than 1 GB can be spared for the expert RAM tier (MemAvailable = " +
              std::to_string(mem_available_bytes() >> 20) + " MiB); free memory or lower --ram";
        return false;
    }

    // Equal byte share per layer: traffic per layer is identical (n_expert_used
    // activations each), so bytes -- not slot count -- is the fair unit.
    const size_t per_layer_bytes = ram_budget / n_layer;
    arena_bytes_ = 0;
    for (uint32_t il = 0; il < n_layer; il++) {
        layer_pool & lp = blk_[il];
        lp.n_slots = (uint32_t) std::max<size_t>(1, per_layer_bytes / lp.block_bytes);
        lp.n_slots = std::min<uint32_t>(lp.n_slots, hot->hp().n_expert);
        arena_bytes_ += (size_t) lp.n_slots * lp.block_bytes;
    }

    // Rounding slots up per layer can push the total past the budget; re-check.
    if (arena_bytes_ > ram_budget) {
        const double shrink = (double) ram_budget / (double) arena_bytes_;
        arena_bytes_ = 0;
        for (uint32_t il = 0; il < n_layer; il++) {
            layer_pool & lp = blk_[il];
            lp.n_slots = (uint32_t) std::max<size_t>(1, (size_t) (lp.n_slots * shrink));
            arena_bytes_ += (size_t) lp.n_slots * lp.block_bytes;
        }
    }

    // Pinned when the device offers a host buffer type. The CUDA host type
    // silently falls back to an ordinary CPU buffer if pinning fails, and that
    // one is neither pinned nor page-aligned, so check both before trusting it.
    arena_pinned_ = false;
    // FTI_LOCK_HOST: anonymous, locked, driver-registered memory instead of the backend's host
    // buffer, which the xe driver may swap out under pressure (fti_io.h).
    // Without the driver import, copies from it are staged and slow (a pageable arena cost 220 -> 80
    // tok/s prefill), so an unregistered block is dropped for the backend's buffer.
    if (host_lock_requested() && cfg.vram_backend && host_block_alloc(arena_block_, arena_bytes_, "expert RAM tier", true)) {
        if (arena_block_.imported) { arena_ = (uint8_t *) arena_block_.p; arena_pinned_ = true; }
        else host_block_free(arena_block_);
    }
    if (!arena_ && cfg.host_buft && !getenv("FTI_PAGEABLE_ARENA")) {
        arena_hostbuf_ = ggml_backend_buft_alloc_buffer(cfg.host_buft, arena_bytes_);
        uint8_t * p = arena_hostbuf_ ? (uint8_t *) ggml_backend_buffer_get_base(arena_hostbuf_) : nullptr;
        if (arena_hostbuf_ && p && ggml_backend_buffer_get_type(arena_hostbuf_) == cfg.host_buft &&
            ((uintptr_t) p % 4096) == 0) {
            arena_ = p;
            arena_pinned_ = true;
        } else {
            if (arena_hostbuf_) ggml_backend_buffer_free(arena_hostbuf_);
            arena_hostbuf_ = nullptr;
            fprintf(stderr, "[fti] pinned expert arena unavailable; using pageable memory\n");
        }
    }
    if (!arena_) arena_ = (uint8_t *) dio_alloc(arena_bytes_);
    if (!arena_) { err = "failed to allocate " + std::to_string(arena_bytes_ >> 20) + " MiB expert arena"; return false; }
    size_t cursor = 0;
    total_slots_ = 0;
    for (uint32_t il = 0; il < n_layer; il++) {
        layer_pool & lp = blk_[il];
        lp.base = arena_ + cursor;
        cursor += (size_t) lp.n_slots * lp.block_bytes;
        lp.slot_expert.assign(lp.n_slots, SLOT_EMPTY);
        lp.slot_valid.assign(lp.n_slots, 0);
        lp.slot_cold.assign(lp.n_slots, 0);
        lp.slot_speculative.assign(lp.n_slots, 0);
        lp.slot_pinned.assign(lp.n_slots, 0);
        lp.slot_soa.assign(lp.n_slots, 0);
        lp.slot_freq.assign(lp.n_slots, 0);
        lp.ef.assign(hot->hp().n_expert, 0);
        lp.lc.assign(hot->hp().n_expert, 0);
        lp.slot_used.assign(lp.n_slots, 0);
        lp.expert_slot.assign(hot->hp().n_expert, -1);
        lp.seen.assign(hot->hp().n_expert, 0);
        lp.hotw.assign(hot->hp().n_expert, 0);
        total_slots_ += lp.n_slots;
    }
    // ---- T0: mirror the same block layout in device memory -----------------
    if (cfg.vram_bytes > 0 && cfg.vram_buft) {
        size_t want = 0;
        std::vector<uint32_t> gslots(n_layer);
        std::vector<size_t>   nat(n_layer, 0);    // natural (unpadded) bytes per expert
        for (uint32_t il = 0; il < n_layer; il++) {
            for (int q = 0; q < EXPERT_NPARTS; q++) {
                blk_[il].g_part_bytes[q] = hot->expert_range(il, 0, (expert_part) q).nbytes;
                nat[il] += blk_[il].g_part_bytes[q];
            }
        }
        // Every layer's slot arrays end with TIER_PAD zeroed bytes. CUDA's MMQ
        // (the batched mul_mat_id kernel) over-reads the last row of a
        // quantised matrix by up to MATRIX_ROW_PADDING elements; ffn_down is
        // 640 wide (640 % 512 != 0), so the last slot of a layer's down array
        // reads into whatever follows -- the next layer's gate array, another
        // quant type, NaN scales. The pad is never written and the lent tail is
        // re-zeroed when it comes back. (T=1 uses mmvq, which reads whole rows
        // only; the bug showed on the batched path as NaN logits on the second
        // turn of a chat, once some experts were VRAM-resident.)
        constexpr size_t TIER_PAD = 4096;
        const size_t per_layer_g = cfg.vram_bytes / n_layer;
        for (uint32_t il = 0; il < n_layer; il++) {
            gslots[il] = (uint32_t) std::min<size_t>(hot->hp().n_expert,
                            std::max<size_t>(1, per_layer_g / nat[il]));
            want += (size_t) gslots[il] * nat[il] + TIER_PAD;
        }
        // Tail slack so a kernel that over-reads past the last row of the last
        // slot (CUDA's MMQ does, by MATRIX_ROW_PADDING) stays inside the buffer.
        want += 1ull << 20;
        // The dynamic part: the last layers' arrays, freed while a prefill
        // runs so its staging, batch buffers and arenas can have that memory.
        // The back-off keeps at least that much: a tier is an optimisation,
        // the prefill is not.
        const size_t lend = cfg.lend_bytes;
        if (lend && want < lend + (1ull << 20)) want = lend + (1ull << 20);
        // Back off rather than fail: the tier is an optimisation, and asking
        // for more than the device has left should cost throughput, not the run.
        // Step down in 4% increments, not quarters: coarse steps threw away up
        // to a quarter of the device memory that was actually free, and 8% steps
        // still turned a 0.4 GB draft head into a 0.73 GB loss of tier; every
        // 2.18 MB block that fits is an expert that computes 3.2x faster.
        // Probe once with the reservation included, then release it, so the
        // back-off converges on a size that still leaves room for the graphs.
        if (ggml_backend_buffer_t probe = ggml_backend_buft_alloc_buffer(cfg.vram_buft, cfg.vram_reserve)) {
            ggml_backend_buffer_free(probe);
        }
        // The largest tier that fits with the reservation, to ~0.2%: a bisection on one scale of every layer's slot
        // count. (The 4% steps this replaced left up to ~1 GB of free device memory unused: a tier asked for 24 or 25 GB
        // came out at the same 22.9 GB; fitted, --vram 24 gives 13,835 blocks instead of 13,649.)
        ggml_backend_buffer_t fit = nullptr;
        const size_t floor_bytes = std::max<size_t>(256ull << 20, lend + (1ull << 20));
        const std::vector<uint32_t> g0 = gslots;
        auto size_at = [&](double s) {
            size_t w = 1ull << 20;
            for (uint32_t il = 0; il < n_layer; il++) {
                gslots[il] = (uint32_t) std::max<size_t>(1, (size_t) (g0[il] * s));
                w += (size_t) gslots[il] * nat[il] + TIER_PAD;
            }
            if (lend && w < lend + (1ull << 20)) w = lend + (1ull << 20);
            return w;
        };
        if (want > floor_bytes && !(fit = alloc_vram(cfg.vram_buft, want + cfg.vram_reserve))) {
            double lo = 0.0, hi = 1.0;
            for (int it = 0; it < 9; it++) {
                const double mid = 0.5 * (lo + hi);
                const size_t w = size_at(mid);
                if (w <= floor_bytes) { lo = mid; continue; }
                if (ggml_backend_buffer_t b = alloc_vram(cfg.vram_buft, w + cfg.vram_reserve)) { ggml_backend_buffer_free(b); lo = mid; }
                else hi = mid;
            }
            want = size_at(lo);
            // A probe that fitted can still miss on the real allocation (something else took memory meanwhile):
            // step down from there as before rather than lose the tier.
            for (double s = lo; want > floor_bytes && !(fit = alloc_vram(cfg.vram_buft, want + cfg.vram_reserve)); ) {
                s *= 0.96;
                want = size_at(s);
            }
        }
        if (fit) ggml_backend_buffer_free(fit);
        if (!fit) {
            fprintf(stderr, "[fti] VRAM tier disabled: no device memory available\n");
        } else {
            // Layout: layers in order; the first layer whose arrays would end
            // past (want - lend) starts the dynamic buffer.
            std::vector<size_t> lbytes(n_layer);
            for (uint32_t il = 0; il < n_layer; il++) lbytes[il] = (size_t) gslots[il] * nat[il] + TIER_PAD;
            uint32_t K = n_layer;
            if (lend) {
                size_t acc = 0;
                for (uint32_t il = 0; il < n_layer; il++) {
                    if (acc + lbytes[il] > want - lend) { K = il; break; }
                    acc += lbytes[il];
                }
            }
            size_t perm_bytes = 1ull << 20, ext_bytes = 0;
            for (uint32_t il = 0; il < K; il++)       perm_bytes += lbytes[il];
            for (uint32_t il = K; il < n_layer; il++) ext_bytes  += lbytes[il];
            if (ext_bytes) ext_bytes += 1ull << 20;
            // The dynamic part: one buffer for layers [K, n_layer), or one per layer with FTI_LEND_FIT (lent by need).
            static const bool lend_fit = getenv("FTI_LEND_FIT") != nullptr;
            vram_buf_ = alloc_vram(cfg.vram_buft, perm_bytes);
            if (vram_buf_ && ext_bytes) {
                if (lend_fit) for (uint32_t il = K; il < n_layer; il++) lend_units_.push_back(lend_unit{ nullptr, lbytes[il], il, il + 1 });
                else          lend_units_.push_back(lend_unit{ nullptr, ext_bytes, K, n_layer });
                bool all = true;
                for (lend_unit & u : lend_units_) all = all && (u.buf = alloc_vram(cfg.vram_buft, u.bytes)) != nullptr;
                if (!all) {   // no split possible: everything permanent, nothing dynamic
                    for (lend_unit & u : lend_units_) if (u.buf) ggml_backend_buffer_free(u.buf);
                    lend_units_.clear();
                    ggml_backend_buffer_free(vram_buf_);
                    vram_buf_ = alloc_vram(cfg.vram_buft, perm_bytes + ext_bytes);
                    K = n_layer; ext_bytes = 0;
                }
            }
            if (!vram_buf_) {
                fprintf(stderr, "[fti] VRAM tier disabled: no device memory available\n");
                for (lend_unit & u : lend_units_) if (u.buf) ggml_backend_buffer_free(u.buf);
                lend_units_.clear();
            } else {
                extra_bytes_ = 0;
                for (const lend_unit & u : lend_units_) extra_bytes_ += u.bytes;
                // Every slot must decode to something finite from the start: the
                // mul_mat_id MoE points experts that live elsewhere at slot 0 with
                // weight 0, and 0 * NaN would poison the sum. Zero bytes decode to
                // zero for every quant type in this model.
                ggml_backend_buffer_clear(vram_buf_, 0);
                for (lend_unit & u : lend_units_) ggml_backend_buffer_clear(u.buf, 0);
                size_t goff_p = 0, goff_e = 0;
                for (uint32_t il = 0; il < n_layer; il++) {
                    layer_pool & lp = blk_[il];
                    lp.g_slots   = gslots[il];
                    lp.g_in_lent = il >= K;
                    const lend_unit * lu = nullptr;
                    for (const lend_unit & u : lend_units_) if (il >= u.il0 && il < u.il1) lu = &u;
                    if (lu && il == lu->il0) goff_e = 0;   // each unit's layers start at its own base
                    lp.g_buf     = lp.g_in_lent ? lu->buf : vram_buf_;
                    size_t & goff = lp.g_in_lent ? goff_e : goff_p;
                    lp.g_off = goff;
                    uint8_t * gbase = (uint8_t *) ggml_backend_buffer_get_base(lp.g_buf);
                    for (int q = 0; q < EXPERT_NPARTS; q++) {
                        lp.g_part[q] = gbase + goff;
                        goff += (size_t) lp.g_slots * lp.g_part_bytes[q];
                    }
                    goff += TIER_PAD;
                    lp.g_slot_expert.assign(lp.g_slots, SLOT_EMPTY);
                    lp.g_valid.assign(lp.g_slots, 0);
                    lp.g_cold.assign(lp.g_slots, 0);
                    lp.g_freq.assign(lp.g_slots, 0);
                    lp.g_used.assign(lp.g_slots, 0);
                    lp.g_used_fetch.assign(lp.g_slots, 0);
                    lp.g_expert_slot.assign(hot->hp().n_expert, -1);
                    total_gslots_ += lp.g_slots;
                }
                // One scratch tensor, repointed per copy: ggml_backend_tensor_set
                // dispatches on tensor->buffer, so this is how host bytes reach VRAM.
                ggml_init_params xp{}; xp.mem_size = ggml_tensor_overhead() * 4; xp.no_alloc = true;
                xfer_ctx_ = ggml_init(xp);
                xfer_ = ggml_new_tensor_1d(xfer_ctx_, GGML_TYPE_I8, 1);
                xfer_->buffer = vram_buf_;
                if (cfg.q2_soa && cfg.vram_backend) {
                    // Ask the backend: a MUL_MAT_ID with a Q2_0_SOA weight, at this model's expert width.
                    ggml_init_params tp{}; tp.mem_size = ggml_tensor_overhead() * 8; tp.no_alloc = true;
                    ggml_context * tc = ggml_init(tp);
                    ggml_tensor * as  = ggml_new_tensor_3d(tc, GGML_TYPE_Q2_0_SOA, 256, 4, 2);
                    ggml_tensor * b   = ggml_new_tensor_3d(tc, GGML_TYPE_F32, 256, 1, 1);
                    ggml_tensor * ids = ggml_new_tensor_2d(tc, GGML_TYPE_I32, 1, 1);
                    ggml_tensor * op  = ggml_mul_mat_id(tc, as, b, ids);
                    q2_soa_ = ggml_backend_supports_op(cfg.vram_backend, op);
                    ggml_free(tc);
                    fprintf(stderr, "[fti] expert VRAM tier: q2_0 parts as Q2_0_SOA %s\n",
                            q2_soa_ ? "(codes and scales in separate aligned arrays)" : "requested, but the backend does not support it: plain q2_0");
                }
                if (cfg.iq4_soa && cfg.vram_backend) {
                    // The same question for IQ4_NL_SOA (ggml-sycl patch 17).
                    ggml_init_params tp{}; tp.mem_size = ggml_tensor_overhead() * 8; tp.no_alloc = true;
                    ggml_context * tc = ggml_init(tp);
                    ggml_tensor * as  = ggml_new_tensor_3d(tc, GGML_TYPE_IQ4_NL_SOA, 256, 4, 2);
                    ggml_tensor * b   = ggml_new_tensor_3d(tc, GGML_TYPE_F32, 256, 1, 1);
                    ggml_tensor * ids = ggml_new_tensor_2d(tc, GGML_TYPE_I32, 1, 1);
                    ggml_tensor * op  = ggml_mul_mat_id(tc, as, b, ids);
                    iq4_soa_ = ggml_backend_supports_op(cfg.vram_backend, op);
                    ggml_free(tc);
                    fprintf(stderr, "[fti] expert VRAM tier: iq4_nl parts as IQ4_NL_SOA %s\n",
                            iq4_soa_ ? "(codes and scales in separate aligned arrays)" : "requested, but the backend does not support it: plain iq4_nl");
                }
                if (cfg.q8_soa && cfg.vram_backend) {
                    // The same question for Q8_0_SOA (ggml-sycl patch 31).
                    ggml_init_params tp{}; tp.mem_size = ggml_tensor_overhead() * 8; tp.no_alloc = true;
                    ggml_context * tc = ggml_init(tp);
                    ggml_tensor * as  = ggml_new_tensor_3d(tc, GGML_TYPE_Q8_0_SOA, 256, 4, 2);
                    ggml_tensor * b   = ggml_new_tensor_3d(tc, GGML_TYPE_F32, 256, 1, 1);
                    ggml_tensor * ids = ggml_new_tensor_2d(tc, GGML_TYPE_I32, 1, 1);
                    ggml_tensor * op  = ggml_mul_mat_id(tc, as, b, ids);
                    q8_soa_ = ggml_backend_supports_op(cfg.vram_backend, op);
                    ggml_free(tc);
                    fprintf(stderr, "[fti] expert VRAM tier: q8_0 parts as Q8_0_SOA %s\n",
                            q8_soa_ ? "(codes and scales in separate aligned arrays)" : "requested, but the backend does not support it: plain q8_0");
                }
                if (cfg.promote_d2d && cfg.vram_backend) {
                    // patch 33: reached through the backend registry (the SYCL backend is loaded dynamically)
                    ggml_backend_dev_t dev = ggml_backend_get_device(cfg.vram_backend);
                    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
                    using side_fn = ggml_backend_t (*)(ggml_backend_t);
                    auto fn = reg ? (side_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_sycl_init_side_queue") : nullptr;
                    side_be_ = fn ? fn(cfg.vram_backend) : nullptr;
                    // the uploads stay on the compute queue, the side queue only carries the read-backs
                    {
                        d2d_ = reg ? (d2d_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_sycl_copy_d2d_async") : nullptr;
                        size_t ent = 0;
                        for (uint32_t il = 0; il < n_layer; il++) {
                            size_t b = 0;
                            for (int q = 0; q < EXPERT_NPARTS; q++) b += (blk_[il].g_part_bytes[q] + 255) & ~(size_t) 255;
                            ent = std::max(ent, b);
                        }
                        const uint32_t ring_n = 16;
                        if (side_be_ && d2d_ && ent) ring_buf_ = alloc_vram(cfg.vram_buft, ent * ring_n + 256);
                        if (ring_buf_) {
                            ring_base_ = (uint8_t *) ggml_backend_buffer_get_base(ring_buf_);
                            ring_entry_ = ent; ring_busy_.assign(ring_n, 0);
                        } else d2d_ = nullptr;
                        fprintf(stderr, "[fti] expert promotions: %s\n", d2d_ ?
                                "victim read-backs staged on device and read back on a side queue (FTI_PROMOTE_D2D)" :
                                "D2D requested, but the backend lacks patch 33/35 or the ring did not fit: unchanged");
                    }
                }
                fprintf(stderr, "[fti] expert VRAM tier: %.2f GB, %zu blocks (%.1f%%)%s\n",
                        (perm_bytes + ext_bytes) / 1e9, total_gslots_,
                        100.0 * (double) total_gslots_ / (double) (n_layer * hot->hp().n_expert),
                        ext_bytes ? (", of which " + std::to_string(n_layer - K) + " layers (" +
                                     std::to_string(ext_bytes >> 20) + " MiB) are handed to the prefill").c_str() : "");
            }
        }
    }

    if (cfg.exclusive) {
        // A swap reads the victim's device bytes straight into a free RAM slot, before the upload that overwrites
        // them on the same in-order stream: it needs the VRAM tier and asynchronous promotions from a pinned arena,
        // and one file (a cold block has other types). Device layouts go back by to_file_layout(): Q2_0_SOA and
        // IQ4_NL_SOA are 18-byte blocks (a 2-byte scale, 16 code bytes) in the file, Q8_0_SOA 34-byte ones (32 codes).
        const char * why = nullptr;
        if (!vram_buf_) why = "no VRAM tier";
        else if (!cfg.vram_backend || !cfg.async_promote || !arena_pinned_) why = "promotions are not asynchronous from a pinned arena";
        else if (cold_) why = "a cold tier is in use";
        else if (ggml_type_size(GGML_TYPE_Q2_0) != 18 || ggml_type_size(GGML_TYPE_IQ4_NL) != 18 ||
                 ggml_type_size(GGML_TYPE_Q8_0) != 34) why = "unexpected block sizes";
        if (why) fprintf(stderr, "[fti] exclusive expert tiers requested but off: %s\n", why);
        else { exclusive_ = true; exclusive_split(hot->hp().n_expert); }
    }

    arena_buf_ = ggml_backend_cpu_buffer_from_ptr(arena_, arena_bytes_);
    if (!arena_buf_) { err = "failed to wrap the expert arena in a ggml buffer"; return false; }

    fprintf(stderr, "[fti] expert RAM tier: %.2f GB arena%s, %zu of %u expert blocks (%.1f%%)\n",
            arena_bytes_ / 1e9, arena_pinned_ ? " (pinned)" : "", total_slots_, n_layer * hot->hp().n_expert,
            100.0 * (double) total_slots_ / (double) (n_layer * hot->hp().n_expert));
    return true;
}

void expert_cache::exclusive_split(uint32_t n_expert) {
    // What each layer's VRAM tier does not hold, in that layer's block bytes; the arena's spare bytes, if any, go to
    // the layers evenly (room for in-flight reads and swaps); a short arena shrinks every layer by the same ratio.
    const uint32_t n_layer = (uint32_t) blk_.size();
    size_t need = 0;
    auto want = [&](const layer_pool & lp) { return swaps_in(lp) ? n_expert - std::min(n_expert, lp.g_slots) : n_expert; };
    for (const layer_pool & lp : blk_) need += (size_t) want(lp) * lp.block_bytes;
    const double ratio = need > arena_bytes_ ? (double) arena_bytes_ / (double) need : 1.0;
    size_t used = 0;
    for (layer_pool & lp : blk_) {
        lp.n_slots = (uint32_t) std::max<size_t>(2, (size_t) (want(lp) * ratio));
        used += (size_t) lp.n_slots * lp.block_bytes;
    }
    // The floor of 2 slots (and the rounding) can overshoot a tight arena: take slots back from the largest layers.
    while (used > arena_bytes_) {
        layer_pool * big = nullptr;
        for (layer_pool & lp : blk_) if (lp.n_slots > 2 && (!big || lp.n_slots > big->n_slots)) big = &lp;
        if (!big) break;   // cannot happen: the arena is >= 1 GB, 2 slots a layer are ~0.15 GB
        big->n_slots--; used -= big->block_bytes;
    }
    if (ratio >= 1.0) {   // spare: a slot more per layer while it fits
        for (bool grew = true; grew; ) {
            grew = false;
            for (layer_pool & lp : blk_)
                if (lp.n_slots < n_expert && used + lp.block_bytes <= arena_bytes_) { lp.n_slots++; used += lp.block_bytes; grew = true; }
        }
    }
    size_t cursor = 0, covered = 0;
    total_slots_ = 0;
    for (layer_pool & lp : blk_) {
        lp.base = arena_ + cursor;
        cursor += (size_t) lp.n_slots * lp.block_bytes;
        lp.slot_expert.assign(lp.n_slots, SLOT_EMPTY);
        lp.slot_valid.assign(lp.n_slots, 0);
        lp.slot_cold.assign(lp.n_slots, 0);
        lp.slot_speculative.assign(lp.n_slots, 0);
        lp.slot_pinned.assign(lp.n_slots, 0);
        lp.slot_freq.assign(lp.n_slots, 0);
        lp.slot_used.assign(lp.n_slots, 0);
        lp.slot_soa.assign(lp.n_slots, 0);
        lp.free_slots.clear();
        std::fill(lp.expert_slot.begin(), lp.expert_slot.end(), -1);
        total_slots_ += lp.n_slots;
        covered += std::min<size_t>(n_expert, (size_t) lp.n_slots + lp.g_slots);
    }
    fprintf(stderr, "[fti] exclusive expert tiers: RAM slots split by what VRAM does not hold -- %zu RAM + %zu VRAM "
                    "slots cover %zu of %u experts (%.1f%%; %.2f GB of RAM needed for all)\n",
            total_slots_, total_gslots_, covered, n_layer * n_expert, 100.0 * covered / (n_layer * n_expert), need / 1e9);
}

void expert_cache::release_slot(layer_pool & lp, int32_t s) {
    const uint16_t e = lp.slot_expert[s];
    if (e != SLOT_EMPTY && e < lp.expert_slot.size() && lp.expert_slot[e] == s) lp.expert_slot[e] = -1;
    lp.slot_expert[s] = SLOT_EMPTY;
    lp.slot_valid[s]  = 0;
    lp.slot_speculative[s] = 0;
    lp.slot_freq[s]   = 0;
    lp.slot_soa[s]    = 0;
    lp.slot_pinned[s] = 0;   // the expert moved to VRAM; a pinned empty slot would never be reused
    if (lp.free_slots.size() < lp.n_slots) lp.free_slots.push_back(s);   // stale entries are skipped when popped
}

void expert_cache::finish_swap(pending_swap & sw) {
    layer_pool & lp = blk_[sw.layer];
    auto in_vram = [&](uint32_t e) {
        const int32_t g = lp.g_expert_slot[e];
        return g >= 0 && lp.g_valid[g] && lp.g_slot_expert[g] == (uint16_t) e;
    };
    // The promoted expert's RAM slot: freed while the expert is VRAM-resident (its bytes were only read). A later
    // promotion in the same window may have displaced it again; then the RAM copy stays and that swap's
    // read-back of it is dropped below (expert_slot already points here).
    const uint32_t e = sw.promoted;
    if (lp.slot_expert[sw.from] == (uint16_t) e && lp.expert_slot[e] == sw.from && in_vram(e)) release_slot(lp, sw.from);
    if (sw.to < 0) return;
    // The victim's bytes have landed in sw.to (marked in flight: slot_expert = victim, slot_valid = 0, not mapped).
    const uint16_t v = sw.victim;
    // a dropped swap queues no read-back (FTI_PROMOTE_D2D): its staged copy is not needed, and its RAM slot is free again
    auto drop = [&] { if (sw.ring >= 0) { ring_busy_[sw.ring] = 0; sw.ring = -1; } };
    if (lp.slot_expert[sw.to] != v || lp.slot_valid[sw.to]) { st_.swap_dropped++; drop(); return; }   // cannot happen: protected
    if (lp.expert_slot[v] >= 0 || in_vram(v)) { st_.swap_dropped++; drop(); release_slot(lp, sw.to); return; }
    lp.expert_slot[v]       = sw.to;
    lp.slot_valid[sw.to]    = 1;
    lp.slot_cold[sw.to]     = 0;
    lp.slot_speculative[sw.to] = 0;
    lp.slot_soa[sw.to]      = 1;
    lp.slot_freq[sw.to]     = std::max<uint32_t>(1, lp.ef[v]);
    lp.slot_used[sw.to]     = ++tick_;
    st_.swaps++;
    sw.mapped = true;
}

// FTI_SWAP_CHECK=1 (diagnostic): the read-back block, in the file's layout, against the file. Run once the bytes have
// landed (the slot is untouched between the mapping and then: nothing reads or refills a layer's pool before its next fetch).
void expert_cache::check_swap(const pending_swap & sw) {
    static const bool check = getenv("FTI_SWAP_CHECK") != nullptr;
    if (check && sw.mapped) {
        layer_pool & lp = blk_[sw.layer];
        const uint16_t v = sw.victim;
        static std::vector<int> fds;
        static uint64_t checked = 0, bad = 0;
        const auto & paths = hot_->shard_paths();
        if (fds.empty()) for (const auto & path : paths) fds.push_back(open_ro(path.c_str()));
        std::vector<uint8_t> blk(lp.block_bytes), file;
        memcpy(blk.data(), slot_ptr(lp, (uint32_t) sw.to), lp.block_bytes);
        soa_to_file(lp, blk.data());
        bool ok = true;
        for (int q = 0; q < EXPERT_NPARTS && ok; q++) {
            const byte_range br = hot_->expert_range(sw.layer, v, (expert_part) q);
            file.resize(br.nbytes);
            ok = br.valid() && pread(fds[br.shard], file.data(), br.nbytes, (off_t) br.offset) == (ssize_t) br.nbytes &&
                 memcmp(file.data(), blk.data() + lp.part_off[q] + lp.part_pay[q], br.nbytes) == 0;
        }
        checked++;
        if (!ok && bad++ < 8) fprintf(stderr, "[fti] swap check: layer %u expert %u read back WRONG\n", sw.layer, (unsigned) v);
        if ((checked & 1023) == 0) fprintf(stderr, "[fti] swap check: %llu read-backs checked, %llu wrong\n",
                                           (unsigned long long) checked, (unsigned long long) bad);
    }
}

void expert_cache::to_file_layout(layer_pool & lp, uint32_t s) {
    if (s >= lp.slot_soa.size() || !lp.slot_soa[s]) return;
    soa_to_file(lp, slot_ptr(lp, s));
    lp.slot_soa[s] = 0;
    st_.swap_converts++;
}

void expert_cache::soa_to_file(const layer_pool & lp, uint8_t * slot) {
    for (int q = 0; q < EXPERT_NPARTS; q++) {
        if (!is_soa(gpu_type(lp.part_type[q]))) continue;
        // Q2_0_SOA / IQ4_NL_SOA / Q8_0_SOA (ggml-sycl patches 09, 17, 31), uploaded as one slice: [codes of every
        // block][scales of every block] -> B-byte blocks, a 2-byte scale then B - 2 code bytes (B = 18, or 34 for q8_0)
        const size_t B = ggml_type_size(lp.part_type[q]), C = B - 2;
        const size_t bytes = lp.g_part_bytes[q], nblk = bytes / B;
        uint8_t * p = slot + lp.part_off[q] + lp.part_pay[q];
        if (soa_scratch_.size() < bytes) soa_scratch_.resize(bytes);
        memcpy(soa_scratch_.data(), p, bytes);
        const uint8_t * codes = soa_scratch_.data(), * scales = codes + nblk * C;
        for (size_t j = 0; j < nblk; j++) {
            p[j * B + 0] = scales[j * 2 + 0];
            p[j * B + 1] = scales[j * 2 + 1];
            memcpy(p + j * B + 2, codes + j * C, C);
        }
    }
}

void expert_cache::shutdown() {
    warm_counts_save();
    if (getenv("FTI_TIER_CHECK")) tier_check("at shutdown");
    settle_promotions();   // copies still reading the arena must land before it goes
    if (side_be_) { ggml_backend_free(side_be_); side_be_ = nullptr; }
    d2d_ = nullptr; landing_.clear();
    if (ring_buf_) { ggml_backend_buffer_free(ring_buf_); ring_buf_ = nullptr; ring_base_ = nullptr; }
    if (xfer_ctx_) { ggml_free(xfer_ctx_); xfer_ctx_ = nullptr; xfer_ = nullptr; }
    if (vram_buf_) { ggml_backend_buffer_free(vram_buf_); vram_buf_ = nullptr; }
    for (lend_unit & u : lend_units_) if (u.buf) ggml_backend_buffer_free(u.buf);
    lend_units_.clear();
    extra_bytes_ = 0;
    total_gslots_ = 0;
    if (arena_buf_) { ggml_backend_buffer_free(arena_buf_); arena_buf_ = nullptr; }
    if (arena_block_.p) { host_block_free(arena_block_); arena_ = nullptr; }
    else if (arena_hostbuf_) { ggml_backend_buffer_free(arena_hostbuf_); arena_hostbuf_ = nullptr; arena_ = nullptr; }
    else if (arena_) { dio_free(arena_); arena_ = nullptr; }
    arena_pinned_ = false;
    blk_.clear();
    io_hot_.shutdown();
    io_pf_.shutdown();
    io_cold_.shutdown();
    pf_pending_.clear();
    pf_reads_outstanding_ = 0;
    total_slots_ = 0;
    arena_bytes_ = 0;
}

// FTI_READ_SPLIT=k: every block-part read is issued as k pieces (alignment-granular),
// so one layer's burst sits deeper in the drive's queue. An experiment knob.
static int read_split() {
    static const int k = getenv("FTI_READ_SPLIT") ? std::max(1, std::min(8, atoi(getenv("FTI_READ_SPLIT")))) : 1;
    return k;
}
template <class F> static void push_pieces(const io_request & r, F && push) {
    const int k = read_split();
    const uint64_t g = dio_align();
    if (k <= 1 || r.nbytes < 2 * g) { push(r); return; }
    const uint64_t piece = ((r.nbytes / k + g - 1) / g) * g;
    for (uint64_t off = 0; off < r.nbytes; off += piece) {
        io_request p = r;
        p.offset = r.offset + off;
        p.nbytes = (uint32_t) std::min<uint64_t>(piece, r.nbytes - off);
        p.dst    = (uint8_t *) r.dst + off;
        push(p);
    }
}

int32_t expert_cache::find_slot(layer_pool & lp, uint32_t expert_id) const {
    const int32_t s = lp.expert_slot[expert_id];
    if (s < 0) return -1;
    if (lp.slot_expert[s] != (uint16_t) expert_id || !lp.slot_valid[s]) return -1;
    return s;
}

int32_t expert_cache::choose_victim(layer_pool & lp, bool claim) {
    // Prefer a never-used slot, else sampled-LFU over 8 candidates. Sampling
    // keeps eviction O(1) while still tracking the heavy skew in routing.
    //
    // A slot claimed earlier in this same fetch() is still in flight -- its read
    // has been submitted but not reaped, so it holds an expert id with
    // slot_valid == 0. Handing it out again would point two experts at one block
    // and let one of them read the other's weights. That produced fluent but
    // wrong output that varied run to run.
    static thread_local uint64_t rng = 0x243F6A8885A308D3ull;
    auto in_flight = [&](uint32_t s) {
        if (lp.slot_expert[s] != SLOT_EMPTY && !lp.slot_valid[s]) return true;   // read in flight
        // Already handed to the caller during this same fetch(): evicting it now
        // would silently repoint an earlier expert at another expert's weights.
        for (int32_t l : live_) if (l == (int32_t) s) return true;
        // An asynchronous promotion may still be reading it.
        for (const pending_rel & r : pending_release_)
            if (r.slot == (int32_t) s && &blk_[r.layer] == &lp) return true;
        return false;
    };

    int32_t best = -1;
    uint64_t best_score = UINT64_MAX;
    for (uint32_t k = 0; k < cfg_.evict_samples; k++) {
        const uint32_t s = (uint32_t) (xorshift(rng) % lp.n_slots);
        if (lp.slot_pinned[s] || in_flight(s)) continue;
        if (lp.slot_expert[s] == SLOT_EMPTY) { lp.slot_soa[s] = 0; return (int32_t) s; }
        // lru    : evict the slot untouched longest.
        // lfu    : evict the expert with the fewest lifetime uses (survives eviction).
        // hybrid : frequency, tie-broken by recency, with recency dominating
        //          once counts are close -- a cheap stand-in for W-TinyLFU.
        uint64_t score;
        switch (cfg_.policy) {
            case config::evict_policy::lfu: score = lp.ef[lp.slot_expert[s]]; break;
            case config::evict_policy::hybrid:
                score = (uint64_t) lp.ef[lp.slot_expert[s]] * 4 + (lp.slot_used[s] >> 4); break;
            default: score = lp.slot_used[s]; break;
        }
        if (score < best_score) { best_score = score; best = (int32_t) s; }
    }
    if (best < 0) {
        for (uint32_t s = 0; s < lp.n_slots; s++)
            if (!lp.slot_pinned[s] && !in_flight(s)) { best = (int32_t) s; break; }
    }
    if (best >= 0 && claim) lp.slot_soa[best] = 0;   // about to be refilled (an empty slot, returned above, holds nothing)
    return best;
}

void expert_cache::fill_handle(const layer_pool & lp, uint32_t slot, expert_handle & h) const {
    uint8_t * base = lp.base + (size_t) slot * lp.block_bytes;
    const bool cold = lp.slot_cold[slot] != 0;
    for (int q = 0; q < EXPERT_NPARTS; q++) {
        h.part[q] = base + lp.part_off[q] + (cold ? lp.cold_pay[q]  : lp.part_pay[q]);
        h.type[q] = cold ? lp.cold_type[q] : lp.part_type[q];
    }
    h.buffer    = arena_buf_;
    h.on_gpu    = false;
    h.from_cold = cold;
    h.slot      = (int32_t) slot;
}

void expert_cache::fill_gpu_handle(const layer_pool & lp, uint32_t gslot, expert_handle & h) const {
    for (int q = 0; q < EXPERT_NPARTS; q++) {
        h.part[q] = lp.g_part[q] + (size_t) gslot * lp.g_part_bytes[q];
        h.type[q] = gpu_type(lp.part_type[q]);
    }
    h.buffer    = lp.g_buf;
    h.on_gpu    = true;
    h.from_cold = false;
    h.slot      = (int32_t) gslot;
    h.late      = false;
}

tier_view expert_cache::gpu_tier(uint32_t layer) const {
    tier_view v;
    if (layer >= blk_.size() || !vram_buf_) return v;
    const layer_pool & lp = blk_[layer];
    if (lp.g_slots == 0 || lp.g_lent) return v;
    for (int q = 0; q < EXPERT_NPARTS; q++) {
        v.part[q]   = lp.g_part[q];
        v.stride[q] = lp.g_part_bytes[q];
        v.type[q]   = gpu_type(lp.part_type[q]);
    }
    v.n_slots = lp.g_slots;
    v.buffer  = lp.g_buf;
    return v;
}

tier_view expert_cache::ram_tier(uint32_t layer) const {
    tier_view v;
    if (layer >= blk_.size() || !arena_) return v;
    const layer_pool & lp = blk_[layer];
    for (int q = 0; q < EXPERT_NPARTS; q++) {
        v.part[q]   = lp.base + lp.part_off[q] + lp.part_pay[q];
        v.stride[q] = lp.block_bytes;
        v.type[q]   = lp.part_type[q];
    }
    v.n_slots = lp.n_slots;
    v.buffer  = arena_buf_;
    return v;
}

tier_view expert_cache::ram_tier_cold(uint32_t layer) const {
    tier_view v;
    if (layer >= blk_.size() || !arena_ || !cold_) return v;
    const layer_pool & lp = blk_[layer];
    for (int q = 0; q < EXPERT_NPARTS; q++) {
        v.part[q]   = lp.base + lp.part_off[q] + lp.cold_pay[q];
        v.stride[q] = lp.block_bytes;
        v.type[q]   = lp.cold_type[q];
    }
    v.n_slots = lp.n_slots;
    v.buffer  = arena_buf_;
    return v;
}

expert_cache::census expert_cache::ram_census() const {
    census c;
    for (const layer_pool & lp : blk_) {
        c.slots += lp.n_slots;
        for (uint32_t s = 0; s < lp.n_slots; s++) {
            const auto e = lp.slot_expert[s];
            if (e == SLOT_EMPTY) { c.empty++; continue; }
            if (!lp.slot_valid[s]) c.inflight++;
            if (lp.slot_cold[s]) { c.cold++; if (e < lp.hotw.size() && lp.hotw[e]) c.cold_hotw++; } else c.hot++;
            if (lp.slot_speculative[s]) c.speculative++;
        }
        for (auto h : lp.hotw) c.hotw_marked += h ? 1 : 0;
    }
    return c;
}

bool expert_cache::would_promote(layer_pool & lp, uint32_t expert_id) {
    if (!vram_buf_ || lp.g_slots == 0 || lp.g_lent) return false;
    static const bool vram_lru = getenv("FTI_VRAM_LRU") != nullptr;
    // A resident unused for 256 decode tokens is replaceable whatever its count (was 24, upstream's constant): with the
    // split MoE a RAM expert left on the CPU runs behind the GPU's MoE, so a promotion (a PCIe upload the next layer
    // waits for) pays less often. Swift IQ3_XXS benchmark: promotions -28%, decode 30.1 -> 29.4 ms/token.
    constexpr uint64_t STALE_FETCHES = 48 * 256;
    static thread_local uint64_t rng = 0x2545F4914F6CDD1Dull;
    uint32_t worst = UINT32_MAX; bool any = false;
    for (uint32_t k = 0; k < 16; k++) {
        const uint32_t s = (uint32_t) (xorshift(rng) % lp.g_slots);
        if (lp.g_slot_expert[s] == SLOT_EMPTY) return true;
        if (lp.g_used[s] >= fetch_epoch_) continue;
        if (vram_lru) return true;
        if (fetch_count_ - lp.g_used_fetch[s] > STALE_FETCHES) return true;
        worst = std::min(worst, lp.ef[lp.g_slot_expert[s]]); any = true;
    }
    return any && lp.ef[expert_id] > worst;
}

bool expert_cache::promote(layer_pool & lp, uint32_t expert_id, int32_t ram_slot) {
    if (!vram_buf_ || lp.g_slots == 0 || lp.g_lent || ram_slot < 0) return false;
    const uint8_t * host_block = slot_ptr(lp, (uint32_t) ram_slot);
    // A block from the cold checkpoint has other quant types and sizes; the
    // per-part device arrays hold one type per part, so it stays on the CPU.
    {
        const int32_t rs = lp.expert_slot[expert_id];
        if (rs >= 0 && lp.slot_cold[rs]) return false;
    }

    // Victim: of 16 sampled slots, the lowest lifetime frequency, and only if
    // the incoming expert is more frequent -- otherwise the tier thrashes.
    // Measured against recency (FTI_VRAM_LRU=1): recency evicts 96 blocks a
    // token and the hot set cycles out to disk (hit 96.1% -> 94.4%, 40% more
    // reads, 20 -> 16 tok/s). What was wrong with frequency was only that a
    // long prefill's counts froze the tier on the prompt's experts; that is
    // handled by capping the warm-up's bump and halving every counter when a
    // prefill ends (lend_end), not by changing the rule.
    // Hybrid, measured both ways on their own: pure recency churns the hot
    // set out to disk at short context (96.1% -> 94.4% hit), pure frequency
    // keeps a long prompt's experts in the tier after it (VRAM-served 59-65%
    // against 80%). So: a resident unused for STALE_FETCHES fetches (256
    // decoded tokens) is replaceable regardless of its count, the oldest of
    // them first; otherwise the least frequent, and only by a more frequent
    // newcomer. FTI_VRAM_LRU=1 is pure recency.
    static const bool vram_lru = getenv("FTI_VRAM_LRU") != nullptr;
    constexpr uint64_t STALE_FETCHES = 48 * 256;   // see would_promote
    static thread_local uint64_t rng = 0x853C49E6748FEA9Bull;
    int32_t  victim = -1, stale = -1;
    uint64_t oldest = UINT64_MAX, stale_oldest = UINT64_MAX;
    uint32_t worst  = UINT32_MAX;
    for (uint32_t k = 0; k < 16; k++) {
        const uint32_t s = (uint32_t) (xorshift(rng) % lp.g_slots);
        if (lp.g_slot_expert[s] == SLOT_EMPTY) { victim = (int32_t) s; stale = -1; break; }
        if (lp.g_used[s] >= fetch_epoch_) continue;              // this token's
        if (vram_lru) { if (lp.g_used[s] < oldest) { oldest = lp.g_used[s]; victim = (int32_t) s; } continue; }
        if (fetch_count_ - lp.g_used_fetch[s] > STALE_FETCHES && lp.g_used_fetch[s] < stale_oldest) {
            stale_oldest = lp.g_used_fetch[s]; stale = (int32_t) s;
        }
        const uint32_t f = lp.ef[lp.g_slot_expert[s]];
        if (f < worst) { worst = f; victim = (int32_t) s; }
    }
    if (stale >= 0) victim = stale;
    if (victim < 0) return false;
    const uint32_t incoming = lp.ef[expert_id];
    if (!vram_lru && stale < 0 && lp.g_slot_expert[victim] != SLOT_EMPTY && worst >= incoming) return false;

    const uint16_t victim_expert = lp.g_slot_expert[victim];
    if (lp.g_slot_expert[victim] != SLOT_EMPTY) lp.g_expert_slot[lp.g_slot_expert[victim]] = -1;

    // Asynchronous when the arena is pinned. The earlier attempt at this
    // measured no gain because the arena was pageable: cudaMemcpyAsync from
    // pageable memory is staged through the driver and blocks the caller
    // regardless. From pinned memory it is a DMA the caller does not wait for.
    // The lifetime hazard that attempt had -- the RAM slot being released and
    // refilled by a disk read while the copy still read it -- is closed by
    // deferring the release to settle_promotions(), after a stream sync.
    last_promote_async_ = cfg_.async_promote && cfg_.vram_backend && arena_pinned_;
    // Exclusive tiers: the victim's device bytes are read into a free RAM slot (else the coldest resident's) on
    // the same in-order stream as the upload below, so the read lands before they are overwritten; the slot is
    // marked in flight (protected, not mapped) until settle_promotions() maps it and frees this expert's.
    if (swaps_in(lp) && last_promote_async_) {
        const uint32_t layer = (uint32_t) (&lp - blk_.data());
        int32_t to = -1, ring = -1;
        if (victim_expert != SLOT_EMPTY && !(lp.g_cold.size() > (size_t) victim && lp.g_cold[victim])) {
            while (!lp.free_slots.empty() && to < 0) {
                const int32_t f = lp.free_slots.back(); lp.free_slots.pop_back();
                if (lp.slot_expert[f] == SLOT_EMPTY && !lp.slot_pinned[f]) to = f;
            }
            if (to < 0) {
                // Look, do not claim: the refill below clears slot_soa[to] itself, and a pick of the promotion's own source slot
                // (possible from the lend refill, the restore and the warm start, where it is not in live_) is discarded -- a
                // claim would have cleared that slot's device-layout flag and the upload below would convert its bytes twice
                to = choose_victim(lp, /*claim=*/false);
                if (to == ram_slot) to = -1;
                if (to >= 0 && lp.slot_expert[to] != SLOT_EMPTY) {
                    if (lp.slot_speculative[to]) st_.pf_wasted++;
                    lp.expert_slot[lp.slot_expert[to]] = -1;
                    st_.evictions++;
                    st_.swap_evictions++;
                }
            }
            if (to < 0) {
                st_.swap_dropped++;
            } else {
                lp.slot_expert[to] = victim_expert;   // in flight: choose_victim() skips it, lookups do not see it
                lp.slot_valid[to]  = 0;
                lp.slot_cold[to]   = 0;
                lp.slot_speculative[to] = 0;
                lp.slot_soa[to]    = 0;
                uint8_t * dst = slot_ptr(lp, (uint32_t) to);
                ring = d2d_ ? ring_take() : -1;
                if (ring >= 0) {
                    // FTI_PROMOTE_D2D: the victim's bytes go to the staging ring, in order before the upload below
                    // overwrites the slot; the read-back to the RAM slot is queued at the layer's settle
                    size_t ro = (size_t) ring * ring_entry_;
                    for (int q = 0; q < EXPERT_NPARTS; q++) {
                        d2d_(cfg_.vram_backend, ring_base_ + ro, lp.g_part[q] + (size_t) victim * lp.g_part_bytes[q], lp.g_part_bytes[q]);
                        ro += (lp.g_part_bytes[q] + 255) & ~(size_t) 255;
                    }
                    st_.d2d_swaps++;
                } else {
                    if (d2d_) st_.d2d_fallback++;
                xfer_->buffer = lp.g_buf;
                for (int q = 0; q < EXPERT_NPARTS; q++) {
                    xfer_->data  = lp.g_part[q] + (size_t) victim * lp.g_part_bytes[q];
                    xfer_->type  = GGML_TYPE_I8;   // raw device bytes; to_file_layout() before a CPU use
                    xfer_->ne[0] = lp.g_part_bytes[q];
                    xfer_->nb[0] = 1;
                    xfer_->nb[1] = xfer_->nb[2] = xfer_->nb[3] = lp.g_part_bytes[q];
                    ggml_backend_tensor_get_async(cfg_.vram_backend, xfer_, dst + lp.part_off[q] + lp.part_pay[q], 0, lp.g_part_bytes[q]);
                    st_.bytes_d2h += lp.g_part_bytes[q];
                }
                }
            }
        }
        { pending_swap ps{ layer, expert_id, ram_slot, victim_expert, to }; ps.ring = ring; pending_swaps_.push_back(ps); }
    }
    xfer_->buffer = lp.g_buf;
    for (int q = 0; q < EXPERT_NPARTS; q++) {
        xfer_->data  = lp.g_part[q] + (size_t) victim * lp.g_part_bytes[q];
        const ggml_type gt = gpu_type(lp.part_type[q]);
        if (is_soa(gt) && !lp.slot_soa[ram_slot]) {
            // One slice of all the part's blocks: the SOA layout depends only on the block count, so this is
            // the same byte arrangement the 2-D/3-D weight views read. The backend reorders on upload.
            xfer_->type  = gt;
            xfer_->ne[0] = (int64_t) (lp.g_part_bytes[q] / ggml_type_size(gt)) * ggml_blck_size(gt);
            xfer_->nb[0] = ggml_type_size(gt);
        } else {
            xfer_->type  = GGML_TYPE_I8;
            xfer_->ne[0] = lp.g_part_bytes[q];
            xfer_->nb[0] = 1;
        }
        xfer_->nb[1] = xfer_->nb[2] = xfer_->nb[3] = lp.g_part_bytes[q];
        const uint8_t * src = host_block + lp.part_off[q] + lp.part_pay[q];
        if (last_promote_async_) ggml_backend_tensor_set_async(cfg_.vram_backend, xfer_, src, 0, lp.g_part_bytes[q]);
        else                     ggml_backend_tensor_set(xfer_, src, 0, lp.g_part_bytes[q]);
        st_.bytes_h2d += lp.g_part_bytes[q];
    }

    lp.g_slot_expert[victim]  = (uint16_t) expert_id;
    lp.g_valid[victim]        = 1;
    lp.g_cold[victim]         = 0;
    lp.g_freq[victim]         = incoming;   // kept for stats only
    lp.g_used[victim]         = tick_;
    lp.g_used_fetch[victim]   = fetch_count_;
    lp.g_expert_slot[expert_id] = victim;
    lp.g_ver++;
    st_.promotions++;
    return true;
}

bool expert_cache::fetch(uint32_t layer, const uint32_t * expert_ids, uint32_t n, expert_handle * out) {
    std::vector<char> ready(n);
    if (!fetch_begin(layer, expert_ids, n, out, (bool *) ready.data())) return false;
    return fetch_end();
}

bool expert_cache::fetch_begin(uint32_t layer, const uint32_t * expert_ids, uint32_t n,
                               expert_handle * out, bool * ready) {
    if (layer >= blk_.size()) return false;
    const auto t_enter = std::chrono::steady_clock::now();
    // Nothing is waited for here. A speculative read for one of these experts
    // that has not landed yet is reported as not ready and settled in
    // fetch_end(), after the demand reads have been submitted, so the caller
    // can compute the experts it already has while both kinds of read land.
    // In-flight slots are never chosen as victims.
    land_layer(layer);   // FTI_PROMOTE_D2D: a layer's pending read-backs land before its pool is used again
    if (!warm_path_.empty() && (fetch_count_ & 0xFFFF) == 0xFFFF) warm_counts_save();
    layer_pool & lp = blk_[layer];
    tick_++;
    fetch_epoch_ = tick_;
    fetch_count_++;
    live_.clear();
    pending_.clear();
    // Mark every VRAM-resident expert of this token as in use BEFORE any
    // promotion runs: a promotion picks a recency victim, and an expert later
    // in this same list still carried last token's tick, so it could be
    // evicted moments before it was looked up -- a disk read if it had no RAM
    // copy. Measured: 94.4% -> hit rate against 96.1% with the old rule.
    if (vram_buf_ && lp.g_slots > 0 && !lp.g_lent)
        for (uint32_t i = 0; i < n; i++) {
            const uint32_t e = expert_ids[i];
            if (e >= lp.g_expert_slot.size()) continue;
            const int32_t gs = lp.g_expert_slot[e];
            if (gs >= 0 && lp.g_valid[gs] && lp.g_slot_expert[gs] == (uint16_t) e) { lp.g_used[gs] = tick_; lp.g_used_fetch[gs] = fetch_count_; }
        }

    // The same for the RAM tier. A resident block of an expert later in this
    // list still carries last token's recency and, for a tail expert, a low
    // count, so a miss earlier in the list could pick it as the victim: a
    // prefetched block evicted moments before it was looked up, and the miss
    // that causes evicts another. Listing them as live protects them.
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t e = expert_ids[i];
        if (e >= lp.expert_slot.size()) continue;
        const int32_t s = lp.expert_slot[e];
        if (s >= 0 && lp.slot_expert[s] == (uint16_t) e) live_.push_back(s);
    }

    // Up to n_expert_used experts x 3 parts in flight for this layer.
    io_request reqs[64 * EXPERT_NPARTS * 8];
    bool       req_cold[64 * EXPERT_NPARTS * 8];
    uint32_t   miss_slot[64];
    uint32_t   miss_expert[64];
    size_t     n_req = 0, n_miss = 0;

    uint32_t promoted = 0;
    const double promote_base = st_.t_promote;

    for (uint32_t i = 0; i < n; i++) {
        const uint32_t e = expert_ids[i];
        st_.lookups++;
        lp.ef[e]++;
        if (lp.lc[e] != UINT32_MAX) lp.lc[e]++;
        if (++ef_ticks_ >= cfg_.age_every) {
            // Halve every counter so old popularity decays; ordering is
            // preserved, and it keeps an early-hot expert from pinning a slot.
            ef_ticks_ = 0;
            for (auto & lay : blk_) for (auto & f : lay.ef) f >>= 1;
        }

        // T0: already in VRAM, so this expert's matmul runs on the GPU.
        if (vram_buf_ && lp.g_slots > 0 && !lp.g_lent) {
            const int32_t gs = lp.g_expert_slot[e];
            if (gs >= 0 && lp.g_valid[gs] && lp.g_slot_expert[gs] == (uint16_t) e) {
                st_.hits++; st_.gpu_hits++;
                lp.g_freq[gs]++;
                lp.g_used[gs] = tick_;
                lp.g_used_fetch[gs] = fetch_count_;
                fill_gpu_handle(lp, (uint32_t) gs, out[i]);
                ready[i] = true;
                continue;
            }
        }

        // Claimed by a speculative read that has not landed: a hit, waited for in
        // fetch_end. A cold block in flight counts too (it used to fall through to
        // the miss path, which read the expert again into a second slot and left the
        // landed block an orphan: with most prefetches cold, a third of them were
        // wasted that way and the RAM tier lost the slots they held -- hit 97.7 ->
        // 88%). If it is a VRAM candidate it is served cold this once and re-read
        // hot at its next reuse.
        {
            const int32_t cs = lp.expert_slot[e];
            if (cs >= 0 && lp.slot_expert[cs] == (uint16_t) e && !lp.slot_valid[cs]) {
                if (lp.slot_cold[cs] && !lp.hotw[e] && would_promote(lp, e)) lp.hotw[e] = 1;
                st_.hits++;
                lp.slot_freq[cs]++;
                lp.slot_used[cs] = ++tick_;
                if (lp.slot_speculative[cs]) { st_.pf_used++; lp.slot_speculative[cs] = 0; }
                live_.push_back(cs);
                fill_handle(lp, (uint32_t) cs, out[i]);
                ready[i] = false;
                pending_.push_back(pending_spec{ e, cs });
                continue;
            }
        }
        const int32_t s = find_slot(lp, e);

        // A block from the cold file is served as it is, unless this expert would
        // now earn a VRAM slot: then it is re-read at full precision on this fetch
        // so the promotion can follow. A cold block cannot be promoted, and the RAM
        // tier's frequency rule would keep it stuck there at CPU speed, holding a
        // slot that VRAM should hold (measured without the re-read: hit 97.7 ->
        // 89.8%, VRAM-served 64 -> 52%). The prefetch and the miss path read the
        // candidates hot by the same rule, so this re-read is left to the blocks
        // whose standing changed between the read and the reuse. (Re-reading every
        // reused cold block, when nothing was read hot yet, doubled the fill:
        // 12 -> 6 tok/s.)
        const bool upgrade = s >= 0 && lp.slot_cold[s] && would_promote(lp, e);
        if (upgrade) lp.hotw[e] = 1;

        if (s >= 0 && !upgrade) {
            st_.hits++;
            lp.slot_freq[s]++;
            lp.slot_used[s] = ++tick_;
            if (lp.slot_speculative[s]) { st_.pf_used++; lp.slot_speculative[s] = 0; }
            live_.push_back(s);
            fill_handle(lp, (uint32_t) s, out[i]);
            ready[i] = true;
            if (promoted < cfg_.max_promotions_per_layer) {
                const auto tp = std::chrono::steady_clock::now();
                if (promote(lp, e, s)) {
                    promoted++;
                    // Hand back the VRAM copy and release the RAM slot. Keeping
                    // both meant the tiers overlapped instead of adding: a
                    // lookup checks VRAM first, so the RAM copy was dead weight
                    // occupying capacity. Freeing it turns RAM+VRAM into one
                    // larger cache. The block itself stays intact for this
                    // token -- nothing can be admitted into the slot until this
                    // layer is fetched again.
                    const int32_t gs = lp.g_expert_slot[e];
                    if (gs >= 0) {
                        fill_gpu_handle(lp, (uint32_t) gs, out[i]);
                        out[i].late = true;
                        st_.gpu_hits++;
                        // The copy may still be reading the slot: keep it
                        // protected until the next stream sync. It stays
                        // resident after that as a fallback (see
                        // settle_promotions).
                        if (last_promote_async_) pending_release_.push_back(pending_rel{ layer, e, s });
                    }
                }
                st_.t_promote += std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - tp).count();
            }
            if (!out[i].on_gpu) to_file_layout(lp, (uint32_t) s);   // a block read back from VRAM, served here
            continue;
        }
        st_.misses++;
        if (upgrade) st_.upgrades++;

        // A miss reads the hot file when the expert would earn a VRAM slot now, by
        // the rule the prefetch applies. Without this a miss during the fill came
        // in cold, was reused while the tier still had empty slots (no re-read
        // then) and sat in RAM unpromotable for the rest of the run.
        if (cold_ && !upgrade && !lp.hotw[e] && would_promote(lp, e)) lp.hotw[e] = 1;
        const bool take_cold = cold_ != nullptr && !upgrade && !lp.hotw[e];
        lp.seen[e] = 1;
        const model_index * src = take_cold ? cold_ : hot_;
        if (take_cold) st_.cold_tier_reads++;

        const int32_t v = upgrade ? s : choose_victim(lp);
        if (v < 0) return false;
        if (!upgrade && lp.slot_expert[v] != SLOT_EMPTY) {
            if (lp.slot_speculative[v]) st_.pf_wasted++;   // prefetched, never used, evicted by a miss
            lp.expert_slot[lp.slot_expert[v]] = -1;
            st_.evictions++;
        }
        lp.slot_expert[v]  = (uint16_t) e;
        lp.slot_valid[v]   = 0;
        lp.slot_freq[v]    = 1;
        lp.slot_used[v]    = ++tick_;
        lp.expert_slot[e]  = v;
        lp.slot_cold[v]    = take_cold ? 1 : 0;
        lp.slot_speculative[v] = 0;
        if (upgrade && e < lp.g_expert_slot.size()) {
            const int32_t gs = lp.g_expert_slot[e];   // discard the stale cold VRAM copy
            if (gs >= 0) { lp.g_slot_expert[gs] = SLOT_EMPTY; lp.g_valid[gs] = 0; lp.g_expert_slot[e] = -1; lp.g_ver++; }
        }
        live_.push_back(v);

        uint8_t * base = slot_ptr(lp, (uint32_t) v);
        for (int q = 0; q < EXPERT_NPARTS; q++) {
            const byte_range br = src->expert_range(layer, e, (expert_part) q);
            if (!br.valid()) return false;
            push_pieces(io_request{ br.shard, br.offset, br.nbytes, base + lp.part_off[q], (uint64_t) n_miss },
                        [&](const io_request & p) { req_cold[n_req] = take_cold; reqs[n_req++] = p; });
            st_.bytes_from_disk += br.nbytes; st_.bytes_disk_fetch += br.nbytes;
        }
        fill_handle(lp, (uint32_t) v, out[i]);
        miss_slot[n_miss]   = (uint32_t) v;
        miss_expert[n_miss] = e;
        ready[i] = false;
        n_miss++;
    }

    inflight_reqs_  = 0;
    inflight_layer_ = layer;
    inflight_slots_.clear();
    inflight_experts_.clear();
    if (n_req == 0) {
        st_.t_submit += std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t_enter).count() - (st_.t_promote - promote_base);
        return true;
    }

    // Submit and return. The device fills these while the caller computes the
    // experts that were already resident. Hot and cold blocks live in different
    // files: each request goes to its file's engine, and fetch_end drains both.
    // (One engine for all of them read hot misses out of the cold shards.)
    io_request hot_reqs[64 * EXPERT_NPARTS * 8], cold_reqs[64 * EXPERT_NPARTS * 8];
    size_t n_hot = 0, n_cold = 0;
    for (size_t k = 0; k < n_req; k++) (req_cold[k] ? cold_reqs[n_cold++] : hot_reqs[n_hot++]) = reqs[k];
    auto submit_all = [&](io_engine & eng, const io_request * rq, size_t n, size_t & inflight) {
        size_t submitted = 0, reaped = 0; uint64_t tags[256];
        while (submitted < n) {
            const size_t k = eng.submit(rq + submitted, n - submitted);
            if (k == 0) {   // ring full: drain one, then keep going
                const size_t got = eng.reap(tags, 256, 1);
                if (got == 0) return false;
                reaped += got; continue;
            }
            submitted += k;
        }
        inflight = n - std::min(n, reaped);
        return true;
    };
    if (!submit_all(io_hot_, hot_reqs, n_hot, inflight_reqs_)) return false;
    if (n_cold && !submit_all(io_cold_, cold_reqs, n_cold, inflight_cold_reqs_)) return false;
    st_.n_bursts++;
    st_.n_reads += n_req;
    st_.t_submit += std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_enter).count() - st_.t_promote + promote_base;
    for (size_t k = 0; k < n_miss; k++) {
        inflight_slots_.push_back((int32_t) miss_slot[k]);
        inflight_experts_.push_back(miss_expert[k]);
    }
    return true;
}

bool expert_cache::read_block_now(layer_pool & lp, uint32_t layer, int32_t slot, uint32_t expert) {
    io_request reqs[EXPERT_NPARTS];
    uint8_t * base = slot_ptr(lp, (uint32_t) slot);
    for (int q = 0; q < EXPERT_NPARTS; q++) {
        const byte_range br = hot_->expert_range(layer, expert, (expert_part) q);
        if (!br.valid()) return false;
        reqs[q] = io_request{ br.shard, br.offset, br.nbytes, base + lp.part_off[q], 0 };
        st_.bytes_from_disk += br.nbytes; st_.bytes_disk_now += br.nbytes;
    }
    size_t submitted = 0; uint64_t tags[16]; size_t reaped = 0;
    while (submitted < EXPERT_NPARTS) {
        const size_t k = io_hot_.submit(reqs + submitted, EXPERT_NPARTS - submitted);
        if (k == 0) { const size_t got = io_hot_.reap(tags, 16, 1); if (got == 0) return false; reaped += got; continue; }
        submitted += k;
    }
    while (reaped < EXPERT_NPARTS) { const size_t got = io_hot_.reap(tags, 16, EXPERT_NPARTS - reaped); if (got == 0) return false; reaped += got; }
    st_.n_reads += EXPERT_NPARTS;
    lp.slot_valid[slot] = 1;
    lp.slot_cold[slot]  = 0;
    return true;
}

int32_t expert_cache::ram_slot_file(uint32_t layer, uint32_t expert) {
    if (layer >= blk_.size() || expert >= hot_->hp().n_expert) return -1;
    land_layer(layer);
    layer_pool & lp = blk_[layer];
    const int32_t s = lp.expert_slot[expert];
    if (s < 0 || lp.slot_expert[s] != (uint16_t) expert || !lp.slot_valid[s] || lp.slot_cold[s]) return -1;
    to_file_layout(lp, (uint32_t) s);
    return s;
}

bool expert_cache::resident_hint(uint32_t layer, uint32_t expert) const {
    if (layer >= blk_.size() || expert >= hot_->hp().n_expert) return false;
    const layer_pool & lp = blk_[layer];
    if (vram_buf_ && lp.g_slots > 0 && !lp.g_lent) {
        const int32_t gs = lp.g_expert_slot[expert];
        if (gs >= 0 && lp.g_valid[gs] && lp.g_slot_expert[gs] == (uint16_t) expert) return true;
    }
    const int32_t s = lp.expert_slot[expert];
    return s >= 0 && lp.slot_expert[s] == (uint16_t) expert && lp.slot_valid[s] && !lp.slot_cold[s];
}

bool expert_cache::fetch_batch(uint32_t layer, const uint32_t * expert_ids, uint32_t n, expert_handle * out,
                               uint8_t * bounce, size_t bounce_bytes) {
    return fetch_batch_begin(layer, expert_ids, n, out, bounce, bounce_bytes) && fetch_batch_end();
}

bool expert_cache::fetch_batch_begin(uint32_t layer, const uint32_t * expert_ids, uint32_t n, expert_handle * out,
                                     uint8_t * bounce, size_t bounce_bytes) {
    if (fb_active_ && !fetch_batch_end()) return false;   // one batch in flight
    if (layer >= blk_.size()) return false;
    land_layer(layer);
    layer_pool & lp = blk_[layer];
    if (!bounce || bounce_bytes < (size_t) n * lp.block_bytes) return false;
    std::vector<io_request> & reqs = fb_reqs_;
    reqs.clear(); reqs.reserve((size_t) n * EXPERT_NPARTS);
    uint32_t n_miss = 0;
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t e = expert_ids[i];
        out[i] = expert_handle{};
        if (e >= hot_->hp().n_expert) return false;
        if (vram_buf_ && lp.g_slots > 0 && !lp.g_lent) {
            const int32_t gs = lp.g_expert_slot[e];
            if (gs >= 0 && lp.g_valid[gs] && lp.g_slot_expert[gs] == (uint16_t) e) { fill_gpu_handle(lp, (uint32_t) gs, out[i]); continue; }
        }
        {
            const int32_t s = lp.expert_slot[e];
            if (s >= 0 && lp.slot_expert[s] == (uint16_t) e && lp.slot_valid[s] && !lp.slot_cold[s]) { to_file_layout(lp, (uint32_t) s); fill_handle(lp, (uint32_t) s, out[i]); continue; }
        }
        // An empty RAM slot takes the block (a fresh session's tier fills with the
        // prompt's experts, as it should); a full tier is left alone and the block
        // goes to the bounce. Never an eviction, never a frequency count.
        int32_t adopt = -1;
        {
            static thread_local uint64_t rng = 0x9E3779B97F4A7C15ull;
            for (int k = 0; k < 16 && lp.n_slots > 0; k++) {
                const uint32_t s = (uint32_t) (xorshift(rng) % lp.n_slots);
                if (lp.slot_expert[s] == SLOT_EMPTY && !lp.slot_pinned[s]) { adopt = (int32_t) s; break; }
            }
        }
        uint8_t * base = adopt >= 0 ? slot_ptr(lp, (uint32_t) adopt) : bounce + (size_t) n_miss * lp.block_bytes;
        if (adopt < 0) n_miss++;
        for (int q = 0; q < EXPERT_NPARTS; q++) {
            const byte_range br = hot_->expert_range(layer, e, (expert_part) q);
            if (!br.valid()) return false;
            reqs.push_back(io_request{ br.shard, br.offset, br.nbytes, base + lp.part_off[q], 0 });
            out[i].part[q] = base + lp.part_off[q] + lp.part_pay[q];
            out[i].type[q] = lp.part_type[q];
            st_.bytes_from_disk += br.nbytes; st_.bytes_disk_batch += br.nbytes;
        }
        out[i].buffer = adopt >= 0 ? arena_buf_ : nullptr; out[i].on_gpu = false; out[i].from_cold = false; out[i].slot = adopt;
        if (adopt >= 0) {
            lp.slot_expert[adopt] = (uint16_t) e; lp.slot_valid[adopt] = 1; lp.slot_freq[adopt] = 1;
            lp.slot_used[adopt] = ++tick_; lp.slot_cold[adopt] = 0; lp.slot_speculative[adopt] = 0; lp.slot_soa[adopt] = 0;
            lp.expert_slot[e] = adopt;
        }
    }
    st_.batch_lookups += n; st_.batch_misses += n_miss;
    // Submit what the engine takes now (the thread backend takes everything, io_uring up to its ring); end does the rest.
    fb_submitted_ = 0; fb_reaped_ = 0; fb_active_ = true;
    while (fb_submitted_ < reqs.size()) {
        const size_t k = io_hot_.submit(reqs.data() + fb_submitted_, std::min<size_t>(64, reqs.size() - fb_submitted_));
        if (k == 0) break;
        fb_submitted_ += k;
    }
    return true;
}

bool expert_cache::fetch_batch_end() {
    if (!fb_active_) return true;
    fb_active_ = false;
    std::vector<io_request> & reqs = fb_reqs_;
    // Every miss's reads, a window at a time.
    uint64_t tags[256];
    while (fb_submitted_ < reqs.size() || fb_reaped_ < reqs.size()) {
        if (fb_submitted_ < reqs.size()) {
            const size_t k = io_hot_.submit(reqs.data() + fb_submitted_, std::min<size_t>(64, reqs.size() - fb_submitted_));
            fb_submitted_ += k;
            if (k > 0 && fb_submitted_ < reqs.size()) continue;
        }
        const size_t got = io_hot_.reap(tags, 256, fb_reaped_ < fb_submitted_ ? 1 : 0);
        if (got == 0 && fb_reaped_ < fb_submitted_) return false;
        fb_reaped_ += got;
        if (fb_submitted_ == reqs.size() && fb_reaped_ == reqs.size()) break;
    }
    st_.n_reads += reqs.size();
    return true;
}

bool expert_cache::settle_pending(const uint32_t * expert_ids, uint32_t n, bool * ready) {
    if (pending_.empty()) return true;
    const auto tw = std::chrono::steady_clock::now();
    layer_pool & lp = blk_[inflight_layer_];
    std::vector<uint32_t> ids; ids.reserve(pending_.size());
    for (const pending_spec & p : pending_) ids.push_back(p.expert);
    wait_state_ = 2;
    prefetch_settle_for(inflight_layer_, ids.data(), (uint32_t) ids.size());
    wait_state_ = 0;
    for (const pending_spec & p : pending_) {
        // The speculative engine lost track of this read (its count drifted and
        // was reset): fetch the block now rather than compute on stale bytes.
        if (lp.slot_expert[p.slot] != (uint16_t) p.expert) return false;
        if (!lp.slot_valid[p.slot] && !read_block_now(lp, inflight_layer_, p.slot, p.expert)) return false;
        if (ready) for (uint32_t i = 0; i < n; i++) if (expert_ids[i] == p.expert) ready[i] = true;
    }
    pending_.clear();
    { const double dw =  std::chrono::duration<double>(std::chrono::steady_clock::now() - tw).count(); st_.t_wait += dw; st_.t_wait_spec += dw; }
    return true;
}

bool expert_cache::fetch_end() {
    if (!settle_pending(nullptr, 0, nullptr)) return false;
    if (inflight_reqs_ == 0 && inflight_cold_reqs_ == 0) return true;
    const auto tw = std::chrono::steady_clock::now();

    auto drain = [&](io_engine & eng, size_t n) {
        uint64_t tags[256]; size_t done = 0;
        while (done < n) { const size_t got = eng.reap(tags, 256, n - done); if (got == 0) return false; done += got; }
        return true;
    };
    wait_state_ = 1;
    const bool ok = drain(io_hot_, inflight_reqs_) && drain(io_cold_, inflight_cold_reqs_);
    wait_state_ = 0;
    if (!ok) {
        fprintf(stderr, "[fti] expert read wait returned short (%zu hot + %zu cold expected): the I/O engine reports nothing in flight\n",
                inflight_reqs_, inflight_cold_reqs_);
    }
    inflight_reqs_ = inflight_cold_reqs_ = 0;
    if (!ok) return false;
    layer_pool & lp = blk_[inflight_layer_];
    for (size_t k = 0; k < inflight_slots_.size(); k++) {
        const int32_t v = inflight_slots_[k];
        if (lp.slot_expert[v] == (uint16_t) inflight_experts_[k]) lp.slot_valid[v] = 1;
    }
    { const double dw =  std::chrono::duration<double>(std::chrono::steady_clock::now() - tw).count(); st_.t_wait += dw; st_.t_wait_demand += dw; }
    st_.bytes_read = io_hot_.stat_bytes + io_cold_.stat_bytes;
    return true;
}

void expert_cache::prefetch(uint32_t layer, const uint32_t * expert_ids, uint32_t n) {
    sync_read r;
    prefetch_start(layer, expert_ids, n, r);
    prefetch_finish(r);
}

void expert_cache::prefetch_start(uint32_t layer, const uint32_t * expert_ids, uint32_t n, sync_read & r) {
    r = sync_read();
    if (layer >= blk_.size()) return;
    land_layer(layer);
    layer_pool & lp = blk_[layer];
    r.layer = layer;
    r.reqs.reserve(64 * EXPERT_NPARTS);
    const size_t cap = 64 * EXPERT_NPARTS;
    for (uint32_t i = 0; i < n && r.reqs.size() + EXPERT_NPARTS <= cap; i++) {
        const uint32_t e = expert_ids[i];
        r.claimed.push_back(-1);
        if (find_slot(lp, e) >= 0) continue;
        const int32_t v = choose_victim(lp);
        if (v < 0) continue;
        if (lp.slot_expert[v] != SLOT_EMPTY) lp.expert_slot[lp.slot_expert[v]] = -1;
        r.claimed.back() = v;
        lp.slot_expert[v] = (uint16_t) e;
        lp.slot_valid[v]  = 0;   // becomes valid only once the read is reaped
        lp.slot_freq[v]   = 1;
        lp.expert_slot[e] = v;
        uint8_t * base = slot_ptr(lp, (uint32_t) v);
        for (int q = 0; q < EXPERT_NPARTS; q++) {   // prefetches always take full precision
            const byte_range br = hot_->expert_range(layer, e, (expert_part) q);
            if (!br.valid()) continue;
            r.reqs.push_back(io_request{ br.shard, br.offset, br.nbytes, base + lp.part_off[q], 0 });
        }
    }
    // Submit what the queue takes now; prefetch_finish() submits the rest and reaps. True fire-and-forget prefetch needs a
    // persistent in-flight table so a later fetch() can wait on a specific block; until that exists, a slot is marked
    // resident only once its read has landed (the same aliasing hazard choose_victim guards against).
    uint64_t tags[256];
    while (r.sub < r.reqs.size()) {
        const size_t k = io_hot_.submit(r.reqs.data() + r.sub, r.reqs.size() - r.sub);
        if (k == 0) break;   // queue full: finish() reaps and goes on
        r.sub += k;
    }
    (void) tags;
}

void expert_cache::prefetch_finish(sync_read & r) {
    if (r.reqs.empty()) return;
    layer_pool & lp = blk_[r.layer];
    io_engine * eng = &io_hot_;
    uint64_t tags[256];
    size_t reaped = 0;
    while (r.sub < r.reqs.size()) {
        const size_t k = eng->submit(r.reqs.data() + r.sub, r.reqs.size() - r.sub);
        if (k == 0) { const size_t got = eng->reap(tags, 256, 1); if (got == 0) return; reaped += got; continue; }
        r.sub += k;
    }
    while (reaped < r.reqs.size()) {
        const size_t got = eng->reap(tags, 256, r.reqs.size() - reaped);
        if (got == 0) return;
        reaped += got;
    }
    for (uint32_t i = 0; i < r.claimed.size(); i++) {
        const int32_t v = r.claimed[i];
        if (v >= 0) lp.slot_valid[v] = 1;
    }
}

void expert_cache::ram_resident_slices(uint32_t layer, std::vector<ram_slice> & out) {
    out.clear();
    if (layer >= blk_.size()) return;
    layer_pool & lp = blk_[layer];
    for (uint32_t s = 0; s < lp.n_slots; s++) {
        if (!lp.slot_valid[s] || lp.slot_cold[s] || lp.slot_expert[s] == SLOT_EMPTY) continue;
        const uint16_t e = lp.slot_expert[s];
        if (e >= lp.expert_slot.size() || lp.expert_slot[e] != (int32_t) s) continue;   // an orphan
        to_file_layout(lp, s);
        ram_slice r; r.expert = e;
        const uint8_t * base = lp.base + (size_t) s * lp.block_bytes;
        for (int q = 0; q < EXPERT_NPARTS; q++) r.part[q] = base + lp.part_off[q] + lp.part_pay[q];
        out.push_back(r);
    }
}

void expert_cache::vram_resident_parts(uint32_t layer, std::vector<vram_slice> & out) {
    out.clear();
    if (layer >= blk_.size() || !vram_buf_) return;
    layer_pool & lp = blk_[layer];
    if (lp.g_slots == 0 || lp.g_lent) return;
    for (uint32_t g = 0; g < lp.g_slots; g++) {
        const uint16_t e = lp.g_slot_expert[g];
        if (e == SLOT_EMPTY || !lp.g_valid[g] || (lp.g_cold.size() > g && lp.g_cold[g])) continue;
        if (lp.g_expert_slot[e] != (int32_t) g) continue;   // stale entry
        vram_slice v; v.expert = e; v.buf = lp.g_buf;
        for (int q = 0; q < EXPERT_NPARTS; q++) {
            v.part[q]  = lp.g_part[q] + (size_t) g * lp.g_part_bytes[q];
            v.type[q]  = gpu_type(lp.part_type[q]);
            v.bytes[q] = lp.g_part_bytes[q];
        }
        out.push_back(v);
    }
}

void expert_cache::land_swaps() {
    if (side_be_ && side_used_) { ggml_backend_synchronize(side_be_); side_used_ = false; }
    for (const pending_swap & sw : landing_) { if (sw.ring >= 0) ring_busy_[sw.ring] = 0; check_swap(sw); }
    landing_.clear();
}

void expert_cache::settle_promotions() {
    if (pending_release_.empty() && pending_swaps_.empty() && landing_.empty() && !side_used_) return;
    const auto t0 = std::chrono::steady_clock::now();
    if (cfg_.vram_backend) ggml_backend_synchronize(cfg_.vram_backend);
    const auto t1 = std::chrono::steady_clock::now();
    // Exclusive tiers: the uploads are done; the victims' bytes land in their RAM slots (FTI_PROMOTE_D2D: queued from
    // the staging ring now, waited for in land_swaps()). The map follows the bytes.
    for (pending_swap & sw : pending_swaps_) finish_swap(sw);
    issue_readbacks();
    for (const pending_swap & sw : pending_swaps_) { if (sw.ring >= 0) landing_.push_back(sw); else check_swap(sw); }
    pending_swaps_.clear();
    land_swaps();
    st_.t_settle_sync   += std::chrono::duration<double>(t1 - t0).count();
    st_.t_settle_finish += std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    // The RAM copy stays. With recency-based VRAM eviction a promoted expert
    // can leave VRAM again soon; if its RAM copy is gone that is a disk read
    // (measured: hit rate 96.1% -> 94.4%, 40% more reads). Lookups check VRAM
    // first, so the RAM copy is never touched again and recency retires it
    // on its own; while it lives it is a fallback. Only the eviction
    // protection is lifted here.
    pending_release_.clear();
}

int32_t expert_cache::ring_take() {
    for (size_t k = 0; k < ring_busy_.size(); k++) {
        const size_t i = (ring_next_ + k) % ring_busy_.size();
        if (!ring_busy_[i]) { ring_busy_[i] = 1; ring_next_ = (uint32_t) (i + 1); return (int32_t) i; }
    }
    return -1;
}

void expert_cache::issue_readbacks() {
    if (!d2d_) return;
    for (pending_swap & sw : pending_swaps_) {
        if (sw.ring < 0 || sw.issued) continue;
        layer_pool & lp = blk_[sw.layer];
        uint8_t * dst = slot_ptr(lp, (uint32_t) sw.to);
        size_t ro = (size_t) sw.ring * ring_entry_;
        xfer_->buffer = ring_buf_;
        for (int q = 0; q < EXPERT_NPARTS; q++) {
            xfer_->data  = ring_base_ + ro;
            xfer_->type  = GGML_TYPE_I8;   // raw device bytes; to_file_layout() before a CPU use
            xfer_->ne[0] = lp.g_part_bytes[q];
            xfer_->nb[0] = 1;
            xfer_->nb[1] = xfer_->nb[2] = xfer_->nb[3] = lp.g_part_bytes[q];
            ggml_backend_tensor_get_async(side_be_, xfer_, dst + lp.part_off[q] + lp.part_pay[q], 0, lp.g_part_bytes[q]);
            st_.bytes_d2h += lp.g_part_bytes[q];
            ro += (lp.g_part_bytes[q] + 255) & ~(size_t) 255;
        }
        sw.issued = true;
        side_used_ = true;
    }
}

void expert_cache::settle_promotions_landed() {
    if (!d2d_) { settle_promotions(); return; }
    if (pending_release_.empty() && pending_swaps_.empty() && landing_.empty()) return;
    settle_promotions_layer_impl(/*sync=*/false);
}

void expert_cache::settle_promotions_layer() {
    if (!d2d_) { settle_promotions(); return; }
    if (pending_release_.empty() && pending_swaps_.empty() && landing_.empty()) return;
    settle_promotions_layer_impl(/*sync=*/true);
}

void expert_cache::settle_promotions_layer_impl(bool sync) {
    const auto t0 = std::chrono::steady_clock::now();
    if (sync) ggml_backend_synchronize(cfg_.vram_backend);   // the uploads and the staging copies have landed
    pending_release_.clear();
    // the read-backs queued at the previous layer's settle have had a layer to land: free their ring entries
    if (!landing_.empty()) land_swaps();
    const auto t1 = std::chrono::steady_clock::now();
    // the metadata exactly as the full settle does it, now (placement is the same as without the mode): the staged
    // bytes are not in their RAM slot yet, but nothing reads or refills this layer's pool before its next fetch
    for (pending_swap & sw : pending_swaps_) finish_swap(sw);
    issue_readbacks();   // queued, not waited for
    for (const pending_swap & sw : pending_swaps_) { if (sw.ring >= 0) landing_.push_back(sw); else check_swap(sw); }
    pending_swaps_.clear();
    st_.t_settle_sync   += std::chrono::duration<double>(t1 - t0).count();
    st_.t_settle_finish += std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
}

// ---- warm start (FTI_WARM_COUNTS) ----
// File: warm_hdr, then n_layer x n_expert u32 decayed counts (ef); version 02 adds n_layer x n_expert u32 lifetime counts
// (lc), the ranking. A version 01 file (ef only) loads with lc = ef.
namespace {
struct warm_hdr { char magic[8]; uint32_t n_layer, n_expert; };
const char WARM_MAGIC_V1[8] = { 'Q', 'W', 'F', 'N', 'E', 'F', '0', '1' };
const char WARM_MAGIC[8]    = { 'Q', 'W', 'F', 'N', 'E', 'F', '0', '2' };
}

bool expert_cache::warm_counts_load(const std::string & path) {
    warm_path_ = path;
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) return false;
    warm_hdr h{};
    const uint32_t n_expert = blk_.empty() ? 0 : (uint32_t) blk_[0].ef.size();
    const size_t   n_all    = (size_t) blk_.size() * n_expert;
    bool ok = fread(&h, sizeof h, 1, f) == 1 && h.n_layer == blk_.size() && h.n_expert == n_expert;
    const bool v2 = ok && memcmp(h.magic, WARM_MAGIC, 8) == 0;
    ok = ok && (v2 || memcmp(h.magic, WARM_MAGIC_V1, 8) == 0);
    std::vector<uint32_t> ef(n_all), lc;
    ok = ok && fread(ef.data(), 4, n_all, f) == n_all;
    if (ok && v2) { lc.resize(n_all); ok = fread(lc.data(), 4, n_all, f) == n_all; }
    fclose(f);
    if (!ok) { fprintf(stderr, "[fti] warm counts: %s does not match this model: ignored\n", path.c_str()); return false; }
    if (!v2) lc = ef;
    warm_lists_.assign(blk_.size(), {});
    size_t ranked = 0;
    for (uint32_t il = 0; il < blk_.size(); il++) {
        layer_pool & lp = blk_[il];
        memcpy(lp.ef.data(), ef.data() + (size_t) il * n_expert, (size_t) n_expert * 4);
        memcpy(lp.lc.data(), lc.data() + (size_t) il * n_expert, (size_t) n_expert * 4);
        std::vector<uint16_t> ord;
        for (uint32_t e = 0; e < n_expert; e++) if (lp.lc[e] || lp.ef[e]) ord.push_back((uint16_t) e);
        std::stable_sort(ord.begin(), ord.end(), [&](uint16_t a, uint16_t b) {
            return lp.lc[a] != lp.lc[b] ? lp.lc[a] > lp.lc[b] : lp.ef[a] > lp.ef[b]; });
        ranked += ord.size();
        warm_lists_[il] = std::move(ord);
    }
    fprintf(stderr, "[fti] warm counts: %s (v%d), %zu of %zu experts ranked\n", path.c_str(), v2 ? 2 : 1, ranked, n_all);
    return true;
}

// atomically: a temp file, renamed over the old one (a killed server leaves the previous good file)
void expert_cache::warm_counts_save() {
    if (warm_path_.empty() || blk_.empty()) return;
    warm_saved_ = std::chrono::steady_clock::now();
    const std::string tmp = warm_path_ + ".tmp";
    FILE * f = fopen(tmp.c_str(), "wb");
    if (!f) return;
    warm_hdr h{}; memcpy(h.magic, WARM_MAGIC, 8); h.n_layer = (uint32_t) blk_.size(); h.n_expert = (uint32_t) blk_[0].ef.size();
    bool ok = fwrite(&h, sizeof h, 1, f) == 1;
    for (const layer_pool & lp : blk_) ok = ok && fwrite(lp.ef.data(), 4, lp.ef.size(), f) == lp.ef.size();
    for (const layer_pool & lp : blk_) ok = ok && fwrite(lp.lc.data(), 4, lp.lc.size(), f) == lp.lc.size();
    ok = (fclose(f) == 0) && ok;
    if (ok) rename(tmp.c_str(), warm_path_.c_str()); else unlink(tmp.c_str());
}

void expert_cache::tier_check(const char * when) {
    if (!vram_buf_) return;
    settle_promotions();
    uint64_t n = 0, bad = 0;
    std::vector<int> fds;
    for (const auto & path : hot_->shard_paths()) fds.push_back(open_ro(path.c_str()));
    std::vector<uint8_t> file;
    for (uint32_t il = 0; il < blk_.size(); il++) {
        layer_pool & lp = blk_[il];
        if (lp.g_lent || lp.g_slots == 0) continue;
        std::vector<uint8_t> blk(lp.block_bytes);
        for (uint32_t g = 0; g < lp.g_slots; g++) {
            const uint16_t e = lp.g_slot_expert[g];
            if (e == SLOT_EMPTY || !lp.g_valid[g] || (lp.g_cold.size() > g && lp.g_cold[g]) || lp.g_expert_slot[e] != (int32_t) g) continue;
            for (int q = 0; q < EXPERT_NPARTS; q++) {
                xfer_->buffer = lp.g_buf;
                xfer_->data  = lp.g_part[q] + (size_t) g * lp.g_part_bytes[q];
                xfer_->type  = GGML_TYPE_I8; xfer_->ne[0] = lp.g_part_bytes[q]; xfer_->nb[0] = 1;
                xfer_->nb[1] = xfer_->nb[2] = xfer_->nb[3] = lp.g_part_bytes[q];
                ggml_backend_tensor_get(xfer_, blk.data() + lp.part_off[q] + lp.part_pay[q], 0, lp.g_part_bytes[q]);
            }
            soa_to_file(lp, blk.data());
            bool ok = true;
            for (int q = 0; q < EXPERT_NPARTS && ok; q++) {
                const byte_range br = hot_->expert_range(il, e, (expert_part) q);
                file.resize(br.nbytes);
                ok = br.valid() && pread(fds[br.shard], file.data(), br.nbytes, (off_t) br.offset) == (ssize_t) br.nbytes &&
                     memcmp(file.data(), blk.data() + lp.part_off[q] + lp.part_pay[q], br.nbytes) == 0;
            }
            n++; if (!ok) bad++;
        }
    }
    for (int fd : fds) close_fd(fd);
    fprintf(stderr, "[fti] tier check (%s): %llu VRAM experts compared with the file, %llu WRONG\n", when, (unsigned long long) n, (unsigned long long) bad);
}

// Fill the tiers from the loaded counts: VRAM through the restore machinery (batched reads into RAM victims, uploads,
// settle), then each layer's next-hottest experts into the RAM tier. Bounded by budget_s.
void expert_cache::warm_start(double budget_s) {
    if (warm_lists_.empty()) return;
    const auto t0 = std::chrono::steady_clock::now();
    auto left = [&] { return budget_s - std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    lend_saved_ = warm_lists_;
    lend_restore(budget_s);
    uint64_t n_vram = st_.lend_restored; st_.lend_restored = 0; st_.lend_restore_bytes = 0; st_.t_lend_restore = 0;
    uint64_t n_ram = 0;
    std::vector<size_t> pos(blk_.size(), 0);
    for (uint32_t il = 0; il < blk_.size(); il++) {   // skip what VRAM holds
        const layer_pool & lp = blk_[il];
        while (pos[il] < warm_lists_[il].size() && lp.g_expert_slot[warm_lists_[il][pos[il]]] >= 0) pos[il]++;
    }
    for (bool any = true; any && left() > 0; ) {
        any = false;
        for (uint32_t il = 0; il < blk_.size() && left() > 0; il++) {
            layer_pool & lp = blk_[il];
            uint32_t have = 0;
            for (uint32_t s = 0; s < lp.n_slots; s++) have += lp.slot_expert[s] != SLOT_EMPTY;
            if (have >= lp.n_slots) continue;
            std::vector<uint32_t> batch;
            while (pos[il] < warm_lists_[il].size() && batch.size() < 32 && have + batch.size() < lp.n_slots) {
                const uint32_t e = warm_lists_[il][pos[il]++];
                if (lp.g_expert_slot[e] < 0 && lp.expert_slot[e] < 0) batch.push_back(e);
            }
            if (batch.empty()) continue;
            any = true;
            prefetch(il, batch.data(), (uint32_t) batch.size());
            n_ram += batch.size();
        }
    }
    prefetch_settle();
    settle_promotions();
    if (getenv("FTI_TIER_CHECK")) tier_check("after warm start");
    fprintf(stderr, "[fti] warm start: %llu experts into VRAM, %llu into RAM in %.2f s\n", (unsigned long long) n_vram,
            (unsigned long long) n_ram, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

static bool lend_restore_on() {
    static const bool on = [] { const char * e = getenv("FTI_LEND_RESTORE"); return e && atoi(e) != 0; }();
    return on;
}

void expert_cache::lend_begin(size_t need) {
    settle_promotions();
    lend_begin_impl(need);
}

void expert_cache::lend_end() {
    lend_end_impl();
    settle_promotions();
}

void expert_cache::lend_begin_impl(size_t need) {
    // The units to lend: the last ones first, until what is lent (already, or now) covers `need`. One unit
    // (FTI_LEND_FIT off) is all or nothing, as before.
    size_t freed = 0;
    for (const lend_unit & u : lend_units_) if (!u.buf) freed += u.bytes;
    std::vector<size_t> pick;
    for (size_t k = lend_units_.size(); k-- > 0 && freed < need; )
        if (lend_units_[k].buf) { pick.push_back(k); freed += lend_units_[k].bytes; }
    if (pick.empty()) return;
    settle_promotions();   // copies still landing in those slots must finish first
    // FTI_LEND_RESTORE: what the lent layers' tiers hold now, hottest first, read back before the next decode.
    // Exclusive tiers drop these blocks to disk (the RAM tier holds what VRAM did not), so without the restore every
    // streamed prompt -- an agent's every turn past ~180 tokens at 70K context -- leaves a third of the tier to be
    // refilled by demand misses during the reply (measured: ~24 non-VRAM experts per step after a turn, ~3 before).
    // A prompt split into passes (time sharing, the boundary checkpoint) lends once per pass; a layer's list is taken
    // the first time it is lent -- later passes would only see the refill of the prompt's own experts.
    if (lend_restore_on()) {
        if (lend_saved_.empty()) { lend_saved_.assign(blk_.size(), {}); lend_saved_taken_.assign(blk_.size(), 0); }
        for (size_t k : pick) for (uint32_t il = lend_units_[k].il0; il < lend_units_[k].il1; il++) {
            layer_pool & lp = blk_[il];
            if (lend_saved_taken_[il]) continue;
            lend_saved_taken_[il] = 1;
            std::vector<std::pair<uint32_t, uint16_t>> res;
            for (uint32_t g = 0; g < lp.g_slots; g++)
                if (lp.g_slot_expert[g] != SLOT_EMPTY && lp.g_valid[g] && !(lp.g_cold.size() > g && lp.g_cold[g]))
                    res.emplace_back(lp.ef[lp.g_slot_expert[g]], lp.g_slot_expert[g]);
            std::stable_sort(res.begin(), res.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
            for (const auto & r : res) lend_saved_[il].push_back(r.second);
        }
    }
    for (size_t k : pick) {
        lend_unit & u = lend_units_[k];
        for (uint32_t il = u.il0; il < u.il1; il++) {
            layer_pool & lp = blk_[il];
            lp.g_lent = true;
            std::fill(lp.g_slot_expert.begin(), lp.g_slot_expert.end(), SLOT_EMPTY);
            std::fill(lp.g_valid.begin(), lp.g_valid.end(), 0);
            std::fill(lp.g_expert_slot.begin(), lp.g_expert_slot.end(), -1);
            lp.g_ver++;
        }
        ggml_backend_buffer_free(u.buf);
        u.buf = nullptr;
    }
    tier_epoch_++;
}

void expert_cache::lend_end_impl() {
    if (!any_lent()) return;
    // A prefill just bumped the prompt's experts' counters (capped, but over
    // many ubatches); halve everything so the generation that follows can
    // displace them as its own routing settles.
    for (layer_pool & lp : blk_) for (auto & f : lp.ef) f >>= 1;
    std::vector<uint8_t> back(blk_.size(), 0);
    bool any = false;
    for (lend_unit & u : lend_units_) {
        if (u.buf) continue;
        u.buf = alloc_vram(cfg_.vram_buft, u.bytes);
        if (!u.buf) {
            static bool warned = false;
            if (!warned) { warned = true; fprintf(stderr, "[fti] could not take the dynamic VRAM tier back after the prefill; those layers stay CPU-served until the next one\n"); }
            continue;
        }
        // Zeroed: slot 0 of every layer is the zero-weight dummy of the mul_mat_id
        // MoE, and stale bytes decoded as this layer's type can be NaN scales.
        ggml_backend_buffer_clear(u.buf, 0);
        uint8_t * gbase = (uint8_t *) ggml_backend_buffer_get_base(u.buf);
        for (uint32_t il = u.il0; il < u.il1; il++) {
            layer_pool & lp = blk_[il];
            lp.g_buf = u.buf;
            size_t goff = lp.g_off;
            for (int q = 0; q < EXPERT_NPARTS; q++) {
                lp.g_part[q] = gbase + goff;
                goff += (size_t) lp.g_slots * lp.g_part_bytes[q];
            }
            lp.g_lent = false;
            back[il] = 1;
        }
        any = true;
    }
    if (!any) return;
    tier_epoch_++;
    // Those layers come back with empty VRAM tiers. Refill them from what the
    // RAM tier holds -- the prefill's warm-up just put the prompt's experts
    // there -- hottest first, up to the tier's size. Asynchronous copies from
    // the pinned arena; the RAM slots are protected until the next settle.
    for (uint32_t il = 0; il < blk_.size(); il++) {
        layer_pool & lp = blk_[il];
        if (!back[il] || lp.g_slots == 0) continue;
        std::vector<std::pair<uint32_t, uint32_t>> cand;   // (ef, expert)
        for (uint32_t s = 0; s < lp.n_slots; s++)
            if (lp.slot_valid[s] && lp.slot_expert[s] != SLOT_EMPTY && !lp.slot_cold[s])
                cand.emplace_back(lp.ef[lp.slot_expert[s]], lp.slot_expert[s]);
        std::sort(cand.begin(), cand.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
        uint32_t n = 0;
        for (const auto & c : cand) {
            if (n >= lp.g_slots) break;
            const uint32_t e = c.second;
            const int32_t  s = lp.expert_slot[e];
            if (s < 0 || !lp.slot_valid[s] || lp.slot_expert[s] != (uint16_t) e) continue;
            if (!promote(lp, e, s)) continue;
            n++;
            st_.warm_promoted++;
            if (last_promote_async_) pending_release_.push_back(pending_rel{ il, e, s });
        }
    }
    if (lend_restore_on() && !lend_saved_.empty()) lend_restore_pending_ = true;   // run before the next decode
}

// FTI_LEND_RESTORE: fill the lent layers' tiers back with what they held before the prefill, hottest first, in
// batches: a batched read into RAM slots (prefetch: the io queue keeps ~100 reads in flight), uploads, then a
// settle, which frees the RAM slots again (exclusive tiers) before the next batch claims victims. Bounded by
// FTI_LEND_RESTORE_MS. Experts the RAM refill above already promoted are skipped.
void expert_cache::lend_restore(double budget_s) {
    static const double budget_env = [] { const char * e = getenv("FTI_LEND_RESTORE_MS"); return (e ? atof(e) : 3000.0) / 1e3; }();
    const double budget = budget_s >= 0 ? budget_s : budget_env;
    const auto t0 = std::chrono::steady_clock::now();
    settle_promotions();   // the refill's uploads land and its RAM slots are released first
    auto in_vram = [](const layer_pool & lp, uint32_t e) {
        const int32_t g = lp.g_expert_slot[e];
        return g >= 0 && lp.g_valid[g] && lp.g_slot_expert[g] == (uint16_t) e;
    };
    uint64_t n_done = 0, bytes = 0;
    bool out_of_time = false;
    // Round robin over the layers, one batch each per round, so a short budget still spreads over every lent layer.
    // Pipelined: while a batch's uploads run, the next layer's batch is already being read; the reads claim RAM victims
    // of another layer's pool (the uploads still read this one's).
    static const uint32_t batch_cap = [] { const char * e = getenv("FTI_LEND_RESTORE_BATCH"); const int v = e ? atoi(e) : 32; return (uint32_t) std::min(64, std::max(1, v)); }();
    std::vector<size_t> pos(blk_.size(), 0);
    size_t rr = 0;
    auto pick = [&](int excl, std::vector<uint32_t> & batch) -> int {   // the next layer (not excl) with a batch to read
        for (size_t k = 0; k < blk_.size(); k++) {
            const uint32_t il = (uint32_t) ((rr + k) % blk_.size());
            if ((int) il == excl) continue;
            if (il >= lend_saved_.size() || pos[il] >= lend_saved_[il].size()) continue;
            layer_pool & lp = blk_[il];
            if (lp.g_lent || lp.g_slots == 0) { pos[il] = lend_saved_[il].size(); continue; }
            uint32_t resident = 0;
            for (uint32_t g = 0; g < lp.g_slots; g++) resident += lp.g_slot_expert[g] != SLOT_EMPTY;
            const uint32_t batch_max = std::max<uint32_t>(1, std::min<uint32_t>(batch_cap, lp.n_slots / 2));   // prefetch() takes <= 64
            batch.clear();
            while (pos[il] < lend_saved_[il].size() && batch.size() < batch_max && resident + batch.size() < lp.g_slots) {
                const uint32_t e = lend_saved_[il][pos[il]++];
                if (!in_vram(lp, e)) batch.push_back(e);
            }
            if (resident + batch.size() >= lp.g_slots) pos[il] = lend_saved_[il].size();   // tier full: done here
            if (batch.empty()) continue;
            rr = il + 1;
            return (int) il;
        }
        return -1;
    };
    std::vector<uint32_t> cur_batch, nxt_batch;
    sync_read cur_r, nxt_r;
    int cur = pick(-1, cur_batch);
    if (cur >= 0) { prefetch_start((uint32_t) cur, cur_batch.data(), (uint32_t) cur_batch.size(), cur_r); prefetch_finish(cur_r); }
    while (cur >= 0) {
        layer_pool & lp = blk_[cur];
        for (uint32_t e : cur_batch) {
            const int32_t s = lp.expert_slot[e];
            if (s < 0 || !lp.slot_valid[s] || lp.slot_cold[s] || lp.slot_expert[s] != (uint16_t) e) continue;
            if (!promote(lp, e, s)) continue;
            if (last_promote_async_) pending_release_.push_back(pending_rel{ (uint32_t) cur, e, s });
            n_done++; bytes += lp.block_bytes;
        }
        out_of_time = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > budget;
        int nxt = -1;
        if (!out_of_time) {
            nxt = pick(cur, nxt_batch);
            if (nxt >= 0) prefetch_start((uint32_t) nxt, nxt_batch.data(), (uint32_t) nxt_batch.size(), nxt_r);   // beside the uploads
        }
        settle_promotions();   // the uploads land and the RAM slots they read are released
        // Only this layer has batches left (the pipelined pick excludes it): read its next one now, unpipelined.
        if (nxt < 0 && !out_of_time && (nxt = pick(-1, nxt_batch)) >= 0)
            prefetch_start((uint32_t) nxt, nxt_batch.data(), (uint32_t) nxt_batch.size(), nxt_r);
        if (nxt >= 0) {
            prefetch_finish(nxt_r);
            cur_batch.swap(nxt_batch);
        }
        cur = nxt;
    }
    lend_saved_.clear();
    lend_saved_taken_.clear();
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    st_.lend_restored += n_done; st_.lend_restore_bytes += bytes; st_.t_lend_restore += dt;
    static const bool quiet = getenv("FTI_LEND_RESTORE_QUIET") != nullptr;
    if (!quiet && budget_s < 0) fprintf(stderr, "[fti] VRAM restore after the prefill: %llu experts, %.2f GB in %.2f s%s\n",
                        (unsigned long long) n_done, bytes / 1e9, dt, out_of_time ? " (time budget reached)" : "");
}

void expert_cache::warm(uint32_t layer, const warm_item * items, uint32_t n, uint32_t n_vram) {
    if (layer >= blk_.size() || n == 0) return;
    land_layer(layer);
    const auto t0 = std::chrono::steady_clock::now();
    layer_pool & lp = blk_[layer];
    live_.clear();

    struct copy { uint8_t * dst; const uint8_t * src; size_t n; };
    std::vector<copy>     copies;
    std::vector<int32_t>  admitted;      // slots filled by this call
    std::vector<uint32_t> to_promote;

    for (uint32_t i = 0; i < n; i++) {
        const uint32_t e = items[i].expert;
        if (e >= lp.ef.size()) continue;
        // Capped: a prompt's raw use counts (hundreds over a long prefill)
        // would outrank anything decode admits afterwards -- promote() only
        // displaces a colder resident -- and the VRAM tier then freezes on the
        // prompt's experts. Measured after a 32K prefill: 34% VRAM-served.
        lp.ef[e]  += std::min<uint32_t>(items[i].count, 4);
        lp.lc[e]   = (uint32_t) std::min<uint64_t>(UINT32_MAX, (uint64_t) lp.lc[e] + std::min<uint32_t>(items[i].count, 4));
        lp.seen[e] = 1;

        if (lp.g_slots > 0) {
            const int32_t gs = lp.g_expert_slot[e];
            if (gs >= 0 && lp.g_valid[gs] && lp.g_slot_expert[gs] == (uint16_t) e) {
                lp.g_freq[gs] += items[i].count;
                continue;                                    // already where it is most useful
            }
        }
        int32_t s = find_slot(lp, e);
        if (s >= 0 && lp.slot_cold[s]) {                     // replace a cold copy outright
            lp.expert_slot[e] = -1; lp.slot_expert[s] = SLOT_EMPTY; lp.slot_valid[s] = 0;
            s = -1;
        }
        if (s < 0) {
            s = choose_victim(lp);
            if (s < 0) continue;
            if (lp.slot_expert[s] != SLOT_EMPTY) {
                if (lp.slot_speculative[s]) st_.pf_wasted++;
                lp.expert_slot[lp.slot_expert[s]] = -1;
                st_.evictions++;
            }
            lp.slot_expert[s]      = (uint16_t) e;
            lp.slot_valid[s]       = 0;                      // valid once the copy is done
            lp.slot_cold[s]        = 0;
            lp.slot_speculative[s] = 0;
            lp.slot_freq[s]        = 1;
            lp.expert_slot[e]      = s;
            uint8_t * base = slot_ptr(lp, (uint32_t) s);
            for (int q = 0; q < EXPERT_NPARTS; q++)
                if (items[i].part[q])
                    copies.push_back(copy{ base + lp.part_off[q] + lp.part_pay[q], items[i].part[q], lp.part_bytes[q] });
            admitted.push_back(s);
        } else {
            lp.slot_freq[s]++;
        }
        lp.slot_used[s] = ++tick_;
        live_.push_back(s);
        if (i < n_vram) to_promote.push_back(e);
    }

    // 48 x ~100 MB of memcpy per ubatch is a second on one core; spread it.
    if (!copies.empty()) {
        const unsigned nt = std::min<unsigned>(8, std::max<unsigned>(1, std::thread::hardware_concurrency() / 2));
        if (copies.size() < 6 || nt <= 1) {
            for (const copy & c : copies) memcpy(c.dst, c.src, c.n);
        } else {
            std::vector<std::thread> th;
            for (unsigned k = 0; k < nt; k++)
                th.emplace_back([&, k] { for (size_t i = k; i < copies.size(); i += nt) memcpy(copies[i].dst, copies[i].src, copies[i].n); });
            for (auto & t : th) t.join();
        }
    }
    for (int32_t s : admitted) lp.slot_valid[s] = 1;
    st_.warm_admitted += admitted.size();

    for (uint32_t e : to_promote) {
        const int32_t s = lp.expert_slot[e];
        if (s < 0 || !lp.slot_valid[s] || lp.slot_expert[s] != (uint16_t) e) continue;
        if (!promote(lp, e, s)) continue;
        st_.warm_promoted++;
        if (last_promote_async_) pending_release_.push_back(pending_rel{ layer, e, s });
    }
    live_.clear();
    st_.t_warm += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

void expert_cache::pin(const std::vector<uint32_t> & packed_keys) {
    for (uint32_t k : packed_keys) {
        const uint32_t l = k >> 16, e = k & 0xFFFF;
        if (l >= blk_.size() || e >= hot_->hp().n_expert) continue;
        const int32_t s = blk_[l].expert_slot[e];
        if (s >= 0) blk_[l].slot_pinned[s] = 1;
    }
}


// Drain completions off the speculative engine, marking each block valid the
// moment its last read has landed. Tags index pf_pending_.
void expert_cache::pf_reap(size_t min_complete) {
    if (pf_reads_outstanding_ == 0) return;
    uint64_t tags[256];
    size_t need = std::min(min_complete, pf_reads_outstanding_);
    do {
        wait_state_ = need > 0 ? 2 : wait_state_;
        const size_t got = io_pf_.reap(tags, 256, need);
        wait_state_ = 0;
        if (got == 0) {
            if (need > 0) {
                // Asked for a completion and got none: the outstanding count has
                // drifted past what the engine holds. Resynchronise rather than
                // wait for a read that is not there.
                fprintf(stderr, "[fti] speculative read count drifted (%zu outstanding, engine idle); resetting\n", pf_reads_outstanding_);
                pf_reads_outstanding_ = 0;
            }
            break;
        }
        for (size_t k = 0; k < got; k++) {
            pf_entry & e = pf_pending_[tags[k]];
            if (e.remaining > 0 && --e.remaining == 0) {
                layer_pool & lp = blk_[e.layer];
                if (lp.slot_expert[e.slot] == (uint16_t) e.expert) lp.slot_valid[e.slot] = 1;
            }
        }
        pf_reads_outstanding_ -= std::min(got, pf_reads_outstanding_);
        need = need > got ? need - got : 0;
    } while (need > 0 && pf_reads_outstanding_ > 0);
}

bool expert_cache::pf_layer_pending(uint32_t layer) const {
    for (const pf_entry & e : pf_pending_)
        if (e.layer == layer && e.remaining > 0) return true;
    return false;
}

// Wait only for the entries targeting `layer` -- the layer whose fetch is about
// to run. Later layers' entries keep flying and go valid whenever they land.
void expert_cache::prefetch_settle_layer(uint32_t layer) {
    while (pf_reads_outstanding_ > 0 && pf_layer_pending(layer)) pf_reap(1);
    if (pf_reads_outstanding_ == 0) pf_pending_.clear();
}

void expert_cache::prefetch_settle_for(uint32_t layer, const uint32_t * ids, uint32_t n) {
    auto needed_pending = [&]() {
        for (const pf_entry & e : pf_pending_) {
            if (e.layer != layer || e.remaining == 0) continue;
            for (uint32_t i = 0; i < n; i++) if (ids[i] == e.expert) return true;
        }
        return false;
    };
    while (pf_reads_outstanding_ > 0 && needed_pending()) pf_reap(1);
    if (pf_reads_outstanding_ == 0) pf_pending_.clear();
}

uint64_t expert_cache::vram_version(uint32_t layer) const {
    return layer < blk_.size() ? blk_[layer].g_ver : 0;
}

void expert_cache::vram_table(uint32_t layer, int32_t * slot, float * mask) const {
    const uint32_t n_expert = hot_->hp().n_expert;
    std::fill(slot, slot + n_expert, 0);
    std::fill(mask, mask + n_expert, 0.0f);
    if (layer >= blk_.size()) return;
    const layer_pool & lp = blk_[layer];
    if (!vram_buf_ || lp.g_slots == 0 || lp.g_lent) return;
    for (uint32_t e = 0; e < n_expert && e < lp.g_expert_slot.size(); e++) {
        const int32_t gs = lp.g_expert_slot[e];
        if (gs >= 0 && lp.g_valid[gs] && lp.g_slot_expert[gs] == (uint16_t) e) { slot[e] = gs; mask[e] = 1.0f; }
    }
}

void expert_cache::prefetch_settle() {
    while (pf_reads_outstanding_ > 0) pf_reap(1);
    pf_pending_.clear();
}

void expert_cache::prefetch_begin(const pf_set * sets, uint32_t n_sets) {
    pf_reap(0);                                   // opportunistic drain
    if (pf_reads_outstanding_ == 0) pf_pending_.clear();
    // The table is tag-addressed and append-only while reads are in flight;
    // this bound should be unreachable (two sets of <= n_expert_used each).
    if (pf_pending_.size() > 4096) prefetch_settle();

    io_request reqs[128 * EXPERT_NPARTS * 8];
    size_t n_req = 0;

    for (uint32_t s = 0; s < n_sets; s++) {
        land_layer(sets[s].layer);
        const uint32_t layer = sets[s].layer;
        if (layer >= blk_.size()) continue;
        layer_pool & lp = blk_[layer];

        for (uint32_t i = 0; i < sets[s].n && n_req + EXPERT_NPARTS * 8 <= sizeof(reqs)/sizeof(reqs[0]); i++) {
            const uint32_t e = sets[s].ids[i];
            if (e >= hot_->hp().n_expert) continue;
            if (lp.g_slots > 0 && lp.g_expert_slot[e] >= 0) continue;   // already in VRAM
            // Resident, being fetched, or already inbound from an earlier
            // prediction (the L+1 and L+2 sets for one layer overlap heavily,
            // and a slot claimed by an in-flight read is not yet `valid`, so
            // find_slot alone would re-claim and re-read it).
            const int32_t cs = lp.expert_slot[e];
            if (cs >= 0 && lp.slot_expert[cs] == (uint16_t) e) continue;

            const int32_t v = choose_victim(lp);
            if (v < 0) continue;
            if (lp.slot_expert[v] != SLOT_EMPTY) {
                // A speculative block that never got used is pure waste; count it.
                if (lp.slot_speculative[v]) st_.pf_wasted++;
                lp.expert_slot[lp.slot_expert[v]] = -1;
                st_.evictions++;
            }
            lp.slot_expert[v]      = (uint16_t) e;
            lp.slot_valid[v]       = 0;      // valid once its reads land
            lp.slot_freq[v]        = 1;
            lp.slot_used[v]        = ++tick_;
            lp.slot_speculative[v] = 1;
            lp.expert_slot[e]      = v;
            lp.seen[e]             = 1;

            const uint64_t tag = (uint64_t) pf_pending_.size();
            pf_pending_.push_back(pf_entry{ layer, e, v, 0 });
            pf_entry & ent = pf_pending_.back();

            uint8_t * base = slot_ptr(lp, (uint32_t) v);
            if (cold_ && !lp.hotw[e] && would_promote(lp, e)) lp.hotw[e] = 1;   // a VRAM candidate is read at full precision
            const bool pf_cold = cold_ != nullptr && !lp.hotw[e];   // the tail comes from the cold file
            lp.slot_cold[v] = pf_cold ? 1 : 0;
            if (pf_cold) st_.cold_tier_reads++;
            for (int q = 0; q < EXPERT_NPARTS; q++) {
                const byte_range br = (pf_cold ? cold_ : hot_)->expert_range(layer, e, (expert_part) q);
                if (!br.valid()) continue;
                push_pieces(io_request{ br.shard + (pf_cold ? (int) n_hot_shards_ : 0), br.offset, br.nbytes, base + lp.part_off[q], tag },
                            [&](const io_request & p) { reqs[n_req++] = p; ent.remaining++; });
                st_.bytes_from_disk += br.nbytes; st_.bytes_disk_pf += br.nbytes;
            }
            if (ent.remaining == 0) {   // nothing to read: mark it now
                if (lp.slot_expert[v] == (uint16_t) e) lp.slot_valid[v] = 1;
                pf_pending_.pop_back();
                continue;
            }
            st_.pf_issued++;
        }
    }

    if (n_req == 0) return;

    // Account each read as it is accepted, so pf_reap can make progress if the
    // ring ever fills mid-submit.
    size_t sub = 0;
    while (sub < n_req) {
        const size_t k = io_pf_.submit(reqs + sub, n_req - sub);
        sub += k;
        pf_reads_outstanding_ += k;
        if (k == 0) pf_reap(1);
    }
}

} // namespace fti
