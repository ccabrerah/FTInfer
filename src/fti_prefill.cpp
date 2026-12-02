#include "fti_prefill.h"

#include <cstdlib>
#include <cstring>
#include <vector>

#include <algorithm>
#include <chrono>
#include <cstdio>

namespace fti {

static const char * PART_SUFFIX[EXPERT_NPARTS] = {
    "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"
};

// Large enough that the device is streaming rather than paying per-request
// latency; 16 MB measured 7.8-9.7 GB/s against 2.8 at 1 MB.
static constexpr size_t CHUNK = 16ull << 20;

// Enough for MATRIX_ROW_PADDING (512) elements of the widest quantised row,
// per part, with room to spare.
static constexpr size_t PAD_SLACK = 1ull << 20;

// Device layout: each part is its 512 expert slices back to back at the natural
// stride, i.e. exactly the GGUF tensor [n, m, 512], so one ggml_mul_mat_id per
// part covers the whole layer. CUDA's MMQ over-reads past the last row of a
// quantised matrix by up to MATRIX_ROW_PADDING elements; between experts that
// lands in the next expert's bytes (finite, and multiplied by zero-padded
// activations), and past expert 511 it lands in PAD_SLACK, which the per-load
// clear keeps zeroed. Natural slices are 512-byte multiples, so every expert
// stays 512-aligned. (The earlier per-expert padded slots were only ever
// needed for that last-expert tail.)
static size_t dev_slot_bytes(size_t nbytes) { return nbytes; }
// Zeroed after each part on every load. MMQ's over-read is at most
// MATRIX_ROW_PADDING (512) elements of one row: under 1 KiB for every type here.
static constexpr size_t TAIL_CLEAR = 8192;

size_t prefill_streamer::device_bytes_for(const model_index * mi) {
    // Worst-case device layout across all layers, plus slack for the tail clear.
    size_t dev_worst = 0;
    for (uint32_t il = 0; il < mi->hp().n_layer; il++) {
        size_t tot = 0;
        for (int q = 0; q < EXPERT_NPARTS; q++)
            tot += dev_slot_bytes(mi->expert_range(il, 0, (expert_part) q).nbytes)
                 * mi->hp().n_expert;
        dev_worst = std::max(dev_worst, tot);
    }
    return dev_worst + PAD_SLACK;   // PAD_SLACK (1 MiB) >= 3 * TAIL_CLEAR
}

prefill_streamer::~prefill_streamer() {
    if (reader_.joinable()) {
        { std::lock_guard<std::mutex> lk(m_); stop_ = true; }
        cv_.notify_all();
        reader_.join();
    }
    release_device();
    for (auto & b : hb_) {
        if (b.buf)    ggml_backend_buffer_free(b.buf);
        if (b.pinned) ggml_backend_buffer_free(b.pinned);
        else if (b.locked.p) host_block_free(b.locked);
        else if (b.p) dio_free(b.p);
    }
    io_.shutdown();
}

bool prefill_streamer::init(const model_index * mi, unsigned io_workers, bool io_threads,
                            ggml_backend_buffer_type_t dev_buft, ggml_backend_t dev_backend,
                            bool overlap, std::string & err) {
    mi_ = mi;
    overlap_ = overlap;
    dev_backend_ = dev_buft ? dev_backend : nullptr;
    // The worker count and the queue depth are not the same number, and passing
    // one as the other capped this streamer at 16 reads in flight while
    // read_into() below asks for 32: the thread backend runs one read per
    // worker, and the io_uring ring is exactly queue_depth deep, so a 16-entry
    // ring answered a 32-deep window with short submits and the sweep ran at
    // half the concurrency it had asked for. The depth is now sized from the
    // window. The thread backend keeps io_workers: that path was measured.
    const unsigned workers = io_workers ? io_workers : 8;
    const unsigned depth   = io_threads ? workers
                                        : (unsigned) std::max<size_t>(2 * PREFILL_READ_WINDOW, workers);
    if (!io_.init(mi->shard_paths(), depth, io_direct_requested(), err,
                  io_threads ? io_engine::backend::threads : io_engine::backend::uring)) {
        return false;
    }

    // Size the staging for the largest layer: a few layers quantise ffn_down at
    // Q8_0 and are meaningfully bigger than the IQ4_NL majority.
    size_t worst = 0;
    for (uint32_t il = 0; il < mi->hp().n_layer; il++) {
        size_t tot = 0;
        for (int q = 0; q < EXPERT_NPARTS; q++) {
            const byte_range r = mi->expert_range(il, 0, (expert_part) q);
            tot += dio_align_up((size_t) r.nbytes * mi->hp().n_expert + dio_align());
        }
        worst = std::max(worst, tot);
    }
    // CUDA's MMQ kernels read quantized rows in MATRIX_ROW_PADDING (512) element
    // chunks, which is why ggml's CUDA buffer type pads every quantized tensor's
    // allocation. Expert ffn_down is [640, 2560] and 640 % 512 = 128, so the
    // kernel over-reads past the end of each expert slice. Packed back to back
    // that is harmless for experts 0..510 -- it lands in the next expert and is
    // multiplied by zero-padded activations -- but past the LAST expert it ran
    // off the end of the staging into uninitialised device memory, and
    // NaN * 0 = NaN. Hence a handful of NaNs, only once a prompt is long enough
    // to route something to expert 511. Slack + a zeroed buffer fixes it.
    stage_bytes_ = worst + PAD_SLACK;

    dev_bytes_ = device_bytes_for(mi);

    // Pinned host staging when there is a device to upload to. Measured on the
    // reference machine: the upload of one layer runs at 11 GB/s from pageable
    // memory as 512 synchronous copies, 21.9 GB/s as one strided copy, and
    // 26.8 GB/s as one strided copy from pinned memory. cudaMallocHost returns
    // page-aligned memory, so O_DIRECT reads land in it directly. Falls back to
    // a plain aligned allocation if the pinned one is refused or misaligned.
    ggml_backend_buffer_type_t host_buft = nullptr;
    if (dev_buft && !getenv("FTI_PREFILL_PAGEABLE")) {
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(dev_buft);
        if (dev) host_buft = ggml_backend_dev_host_buffer_type(dev);
    }
    const int n_bufs = overlap_ ? 2 : 1;
    const bool lock = host_lock_requested() && dev_buft && !getenv("FTI_PREFILL_PAGEABLE");
    host_pinned_ = host_buft != nullptr;
    for (int i = 0; i < n_bufs; i++) {
        // FTI_LOCK_HOST: used only when registered with the driver (see expert_cache::init).
        if (lock && host_block_alloc(hb_[i].locked, stage_bytes_, "prefill staging", false) && !hb_[i].locked.imported)
            host_block_free(hb_[i].locked);
        if (hb_[i].locked.p) {
            hb_[i].p = (uint8_t *) hb_[i].locked.p;
        } else if (host_buft) {
            ggml_backend_buffer_t pb = ggml_backend_buft_alloc_buffer(host_buft, stage_bytes_);
            uint8_t * p = pb ? (uint8_t *) ggml_backend_buffer_get_base(pb) : nullptr;
            // The CUDA host type silently hands back an ordinary CPU buffer when
            // pinning fails; that one is neither pinned nor page-aligned.
            if (pb && p && ggml_backend_buffer_get_type(pb) == host_buft && ((uintptr_t) p % 4096) == 0) {
                hb_[i].pinned = pb;
                hb_[i].p      = p;
            } else {
                if (pb) ggml_backend_buffer_free(pb);
                host_pinned_ = false;
            }
        }
        if (!hb_[i].p) hb_[i].p = (uint8_t *) dio_alloc(stage_bytes_);
        if (!hb_[i].p) {
            err = "failed to allocate " + std::to_string(stage_bytes_ >> 20) + " MiB prefill staging";
            return false;
        }
        memset(hb_[i].p, 0, stage_bytes_);
        hb_[i].buf = ggml_backend_cpu_buffer_from_ptr(hb_[i].p, stage_bytes_);
        if (!hb_[i].buf) { err = "failed to wrap the prefill staging buffer"; return false; }
    }
    dev_buft_ = dev_buft;   // allocated lazily, see ensure_device()
    if (overlap_) reader_ = std::thread(&prefill_streamer::reader_loop, this);

    fprintf(stderr, "[fti] prefill streamer: host %d x %.2f GB%s, device %.2f GB (%s), %zu MB chunks%s\n",
            n_bufs, stage_bytes_ / 1e9, host_pinned_ ? " (pinned)" : "", dev_bytes_ / 1e9,
            dev_buft_ ? "device, allocated per prefill" : "host",
            CHUNK >> 20, overlap_ ? ", read-ahead on" : "");
    return true;
}

bool prefill_streamer::ensure_device(std::string & err) {
    if (!dev_buft_ || dev_buf_) return true;
    dev_buf_ = ggml_backend_buft_alloc_buffer(dev_buft_, dev_bytes_);
    if (!dev_buf_) { err = "failed to allocate the prefill device staging (" + std::to_string(dev_bytes_ >> 20) + " MiB)"; return false; }
    dev_base_ = (uint8_t *) ggml_backend_buffer_get_base(dev_buf_);
    // Any over-read now lands on zeros rather than whatever the allocator
    // handed us.
    ggml_backend_buffer_clear(dev_buf_, 0);
    ggml_init_params xp{}; xp.mem_size = ggml_tensor_overhead() * 4; xp.no_alloc = true;
    xfer_ctx_ = ggml_init(xp);
    xfer_ = ggml_new_tensor_1d(xfer_ctx_, GGML_TYPE_I8, (int64_t) dev_bytes_);
    xfer_->buffer = dev_buf_;
    xfer_->data   = dev_base_;
    loaded_ = UINT32_MAX;   // whatever the host holds is not on the device
    return true;
}

void prefill_streamer::release_device() {
    if (xfer_ctx_) { ggml_free(xfer_ctx_); xfer_ctx_ = nullptr; xfer_ = nullptr; }
    if (dev_buf_)  { ggml_backend_buffer_free(dev_buf_); dev_buf_ = nullptr; }
    dev_base_ = nullptr;
    loaded_   = UINT32_MAX;
}

// The actual read, into buffer `b`. Runs on the reader thread when overlap is
// on and on the caller otherwise -- never both at once, so the io engine has a
// single user.
static double pft_ms() {   // FTI_PF_TRACE: ms since the first call
    static const auto t0 = std::chrono::steady_clock::now();
    return 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
static bool pft_on() { static const bool on = getenv("FTI_PF_TRACE") != nullptr; return on; }

bool prefill_streamer::read_into(hbuf & b, uint32_t layer, std::string & err) {
    const uint32_t n_expert = mi_->hp().n_expert;

    size_t off = 0;
    std::vector<io_request> reqs;
    struct copy_job { uint8_t * dst; const uint8_t * src; size_t n; };
    std::vector<copy_job> copies;
    for (int q = 0; q < EXPERT_NPARTS; q++) {
        const byte_range r0 = mi_->expert_range(layer, 0, (expert_part) q);
        if (!r0.valid()) { err = "missing expert tensor"; return false; }
        const tensor_ref * t = mi_->find("blk." + std::to_string(layer) + "." + PART_SUFFIX[q]);
        b.ptype[q] = t ? t->type : GGML_TYPE_F32;
        b.slice[q] = r0.nbytes;

        // All n_expert slices are contiguous from the first one, so this is one
        // sequential range; O_DIRECT wants the start rounded down.
        const uint64_t begin = dio_align_down(r0.offset);
        const size_t   span  = dio_align_up((r0.offset - begin) + (size_t) r0.nbytes * n_expert);
        b.part_off[q] = off;
        b.part_pad[q] = r0.offset - begin;
        if (getenv("FTI_CHECK_STRIDE")) {
            // Everything here assumes expert e lives at r0.offset + e*r0.nbytes
            // in the same shard. Verify that against the index for the last
            // expert, which is the one producing NaN.
            const byte_range rl = mi_->expert_range(layer, n_expert - 1, (expert_part) q);
            const uint64_t assumed = r0.offset + (uint64_t) (n_expert - 1) * r0.nbytes;
            fprintf(stderr, "[stride] layer %2u part %d: e0 shard=%d off=%llu nbytes=%u | "
                            "e511 shard=%d off=%llu nbytes=%u | assumed=%llu %s\n",
                    layer, q, r0.shard, (unsigned long long) r0.offset, r0.nbytes,
                    rl.shard, (unsigned long long) rl.offset, rl.nbytes,
                    (unsigned long long) assumed,
                    (rl.offset == assumed && rl.shard == r0.shard && rl.nbytes == r0.nbytes)
                        ? "OK" : "*** MISMATCH ***");
        }

        // Slices the RAM tier holds are copied from it (below, while the reads
        // are in flight) and split the sequential range into runs of missing
        // experts; each run is read in CHUNK pieces from its aligned edges. An
        // aligned edge may re-read the fringe of a held slice: the same bytes.
        std::vector<const uint8_t *> held(n_expert, nullptr);
        for (const ram_slice & r : b.residents) if (r.expert < n_expert) held[r.expert] = r.part[q];
        auto in_vram = [&](uint32_t x) { return x < b.in_vram.size() && b.in_vram[x]; };
        for (uint32_t e = 0; e < n_expert; ) {
            if (in_vram(e)) { bytes_from_vram += r0.nbytes; e++; continue; }   // copied on the device at load
            if (held[e]) {
                copies.push_back(copy_job{ b.p + off + b.part_pad[q] + (size_t) e * r0.nbytes, held[e], r0.nbytes });
                bytes_from_ram += r0.nbytes;
                e++; continue;
            }
            uint32_t e2 = e + 1;
            while (e2 < n_expert && !held[e2] && !in_vram(e2)) e2++;
            const uint64_t rs = r0.offset + (uint64_t) e * r0.nbytes, re = r0.offset + (uint64_t) e2 * r0.nbytes;
            const uint64_t a0 = dio_align_down(rs), a1 = std::min<uint64_t>(dio_align_up(re), begin + span);
            for (uint64_t p = a0; p < a1; p += CHUNK) {
                const size_t len = (size_t) std::min<uint64_t>(CHUNK, a1 - p);
                reqs.push_back(io_request{ r0.shard, p, (uint32_t) len, b.p + off + (size_t) (p - begin), 0 });
            }
            bytes_read += a1 - a0;
            e = e2;
        }
        off += span;
    }

    // Keep the device busy: submit a window, drain, refill.
    const size_t WINDOW = PREFILL_READ_WINDOW;
    uint64_t tags[256];
    size_t i = 0, done = 0;
    // `done` counts completions, not bytes: both backends report a short read
    // as a completion and only bump stat_errors. Without this snapshot a
    // truncated chunk leaves the previous layer's experts in that slice of the
    // staging and the MoE computes on them -- fluent, wrong, and unrepeatable.
    const uint64_t err0 = io_.stat_errors;
    // The tier's slices are copied while the first window of reads is in flight.
    size_t ci = 0;
    while (done < reqs.size()) {
        while (i < reqs.size() && io_.in_flight() < WINDOW) {
            const size_t k = io_.submit(&reqs[i], std::min(WINDOW - io_.in_flight(), reqs.size() - i));
            if (k == 0) break;
            i += k;
        }
        if (ci < copies.size()) { const copy_job & c = copies[ci++]; memcpy(c.dst, c.src, c.n); continue; }
        const size_t got = io_.reap(tags, 256, 1);
        if (got == 0) { err = "prefill expert read failed"; return false; }
        done += got;
    }
    for (; ci < copies.size(); ci++) memcpy(copies[ci].dst, copies[ci].src, copies[ci].n);
    if (io_.stat_errors != err0) { err = "prefill expert read short or failed"; return false; }
    return true;
}

void prefill_streamer::reader_loop() {
    for (;;) {
        int32_t layer; int t;
        {
            std::unique_lock<std::mutex> lk(m_);
            cv_.wait(lk, [&] { return stop_ || want_layer_ >= 0 || !ahead_q_.empty(); });
            if (stop_) return;
            if (want_layer_ < 0) {   // an ahead read (FTI_CB_AHEAD)
                const int r = ahead_q_.front();
                ahead_q_.erase(ahead_q_.begin());
                ahead_running_ = r;
                ar_[r].queued = false;
                lk.unlock();
                const auto ta0 = std::chrono::steady_clock::now();
                const bool ok = read_ahead(ar_[r]);
                ar_[r].t_done = std::chrono::steady_clock::now();
                ar_[r].t_read = std::chrono::duration<double>(ar_[r].t_done - ta0).count();
                lk.lock();
                ar_[r].ready = ok; ar_[r].failed = !ok;
                ahead_running_ = -1;
                cv_.notify_all();
                continue;
            }
            layer = want_layer_; t = want_buf_;
            want_layer_ = -1;
            reading_ = true;
        }
        std::string e;
        const auto tr0 = std::chrono::steady_clock::now();
        if (pft_on()) fprintf(stderr, "[pft] t=%.0f reader start layer %d\n", pft_ms(), layer);
        const uint64_t nv0 = bytes_read, nr0 = bytes_from_ram, nvr0 = bytes_from_vram;
        const bool ok = read_into(hb_[t], (uint32_t) layer, e);
        { static const bool tr = getenv("FTI_PF_TRACE") != nullptr;
          if (pft_on()) fprintf(stderr, "[pft] t=%.0f reader end layer %d\n", pft_ms(), layer);
          if (tr) fprintf(stderr, "[pftrace] layer %2d reader: %.1f ms (nvme %.0f MB, ram %.0f MB, vram %.0f MB)\n", layer,
                  1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - tr0).count(), (bytes_read - nv0) / 1e6,
                  (bytes_from_ram - nr0) / 1e6, (bytes_from_vram - nvr0) / 1e6); }
        {
            std::lock_guard<std::mutex> lk(m_);
            hb_[t].ready  = ok;
            hb_[t].failed = !ok;
            if (!ok) reader_err_ = e;
            reading_ = false;
        }
        cv_.notify_all();
    }
}

void prefill_streamer::wait_buffer_idle_locked(std::unique_lock<std::mutex> & lk, int buf) {
    if (want_layer_ >= 0 && want_buf_ == buf) { hb_[buf].layer = -1; want_layer_ = -1; }   // queued, unstarted: cancel
    cv_.wait(lk, [&] { return !(reading_ && want_buf_ == buf); });                         // landing: wait it out
}

uint8_t * prefill_streamer::borrow_scratch(size_t & bytes) {
    bytes = hb_[0].p ? stage_bytes_ : 0;
    if (!hb_[0].p) return nullptr;
    std::unique_lock<std::mutex> lk(m_);
    if (hb_[0].layer >= 0 || (want_layer_ >= 0 && want_buf_ == 0) || (reading_ && want_buf_ == 0)) {
        wait_buffer_idle_locked(lk, 0);
        hb_[0].layer = -1; hb_[0].ready = false; hb_[0].failed = false;
        hb_[0].vres.clear(); hb_[0].in_vram.clear(); hb_[0].residents.clear();
    }
    return hb_[0].p;
}

bool prefill_streamer::ahead_start(uint32_t layer, const std::vector<uint32_t> & experts) {
    if (!overlap_ || !hb_[1].p || experts.empty()) return false;
    const uint32_t n_expert = mi_->hp().n_expert;
    std::unique_lock<std::mutex> lk(m_);
    if (stop_) return false;
    // the second staging is ours for the batch: no regular read in it, and it no longer holds a layer
    if (hb_[1].layer >= 0 || (want_layer_ >= 0 && want_buf_ == 1) || (reading_ && want_buf_ == 1)) {
        wait_buffer_idle_locked(lk, 1);
        hb_[1].layer = -1; hb_[1].ready = false; hb_[1].failed = false;
        hb_[1].vres.clear(); hb_[1].in_vram.clear(); hb_[1].residents.clear();
    }
    const int ri = (int) (layer % 2);
    ahead_region & r = ar_[ri];
    // a read still landing in this region (its layer never waited for) finishes first; a queued one is dropped
    if (r.queued) { ahead_q_.erase(std::remove(ahead_q_.begin(), ahead_q_.end(), ri), ahead_q_.end()); r.queued = false; }
    cv_.wait(lk, [&] { return ahead_running_ != ri; });
    const size_t region = (stage_bytes_ / 2) & ~(size_t) (FTI_DIO_PAGE - 1);
    r.base = hb_[1].p + (size_t) ri * region;
    r.slot = 0;
    for (int q = 0; q < EXPERT_NPARTS; q++) {
        const byte_range r0 = mi_->expert_range(layer, 0, (expert_part) q);
        if (!r0.valid()) return false;
        r.qoff[q] = r.slot;
        // any payload offset: the aligned read covers at most one alignment unit before it and the rounding after
        r.slot += (size_t) dio_align_up((uint64_t) r0.nbytes + dio_align());
        r.slot  = (r.slot + FTI_DIO_PAGE - 1) & ~(size_t) (FTI_DIO_PAGE - 1);
    }
    const size_t cap = r.slot ? region / r.slot : 0;
    r.layer = (int32_t) layer;
    r.ready = r.failed = false;
    r.experts.clear();
    r.idx.assign(n_expert, -1);
    for (uint32_t e : experts) {
        if (r.experts.size() >= cap) break;
        if (e >= n_expert || r.idx[e] >= 0) continue;
        r.idx[e] = (int32_t) r.experts.size();
        r.experts.push_back(e);
    }
    r.pad.assign(r.experts.size() * EXPERT_NPARTS, 0);
    if (r.experts.empty()) { r.layer = -1; return false; }
    r.queued = true;
    ahead_q_.push_back(ri);
    cv_.notify_all();
    return true;
}

bool prefill_streamer::ahead_list(uint32_t layer, std::vector<int32_t> & idx) const {
    const ahead_region & r = ar_[layer % 2];
    if (r.layer != (int32_t) layer) return false;   // main thread only writes layer/idx; the reader reads them
    idx = r.idx;
    return true;
}

bool prefill_streamer::ahead_wait(uint32_t layer) {
    const int ri = (int) (layer % 2);
    const auto t0 = std::chrono::steady_clock::now();
    std::unique_lock<std::mutex> lk(m_);
    ahead_region & r = ar_[ri];
    if (r.layer != (int32_t) layer) return false;
    cv_.wait(lk, [&] { return stop_ || r.ready || r.failed; });
    const double dw = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    t_ahead_wait += dw;
    static const bool tr = getenv("FTI_CB_AHEAD_TRACE") != nullptr;
    if (tr) fprintf(stderr, "[ahead] layer %2u: %zu experts, read %.1f ms, done %.1f ms before the wait, waited %.1f ms\n", layer,
                    r.experts.size(), r.t_read * 1e3,
                    r.ready ? std::max(0.0, std::chrono::duration<double>(t0 - r.t_done).count() * 1e3) : 0.0, dw * 1e3);
    return r.ready;
}

const uint8_t * prefill_streamer::ahead_part(uint32_t layer, int32_t k, expert_part part) const {
    const ahead_region & r = ar_[layer % 2];
    if (r.layer != (int32_t) layer || k < 0 || (size_t) k >= r.experts.size()) return nullptr;
    return r.base + (size_t) k * r.slot + r.qoff[part] + r.pad[(size_t) k * EXPERT_NPARTS + part];
}

void prefill_streamer::ahead_finish() {
    std::unique_lock<std::mutex> lk(m_);
    for (int i : ahead_q_) ar_[i].queued = false;
    ahead_q_.clear();
    cv_.wait(lk, [&] { return ahead_running_ < 0; });
    for (ahead_region & r : ar_) { r.layer = -1; r.ready = r.failed = false; }
}

// Reader thread: each place's three parts, one aligned read each, a window of them in flight.
bool prefill_streamer::read_ahead(ahead_region & r) {
    std::vector<io_request> reqs;
    reqs.reserve(r.experts.size() * EXPERT_NPARTS);
    for (size_t k = 0; k < r.experts.size(); k++) {
        for (int q = 0; q < EXPERT_NPARTS; q++) {
            const byte_range br = mi_->expert_range((uint32_t) r.layer, r.experts[k], (expert_part) q);
            if (!br.valid()) return false;
            const uint64_t a0 = dio_align_down(br.offset);
            r.pad[k * EXPERT_NPARTS + q] = (uint32_t) (br.offset - a0);
            reqs.push_back(io_request{ br.shard, a0, dio_padded_size(br.offset, br.nbytes), r.base + k * r.slot + r.qoff[q], 0 });
            bytes_ahead += br.nbytes;
        }
    }
    const size_t WINDOW = PREFILL_READ_WINDOW;
    const uint64_t err0 = io_.stat_errors;
    uint64_t tags[256];
    size_t i = 0, done = 0;
    while (done < reqs.size()) {
        while (i < reqs.size() && io_.in_flight() < WINDOW) {
            const size_t k = io_.submit(&reqs[i], std::min(WINDOW - io_.in_flight(), reqs.size() - i));
            if (k == 0) break;
            i += k;
        }
        const size_t got = io_.reap(tags, 256, 1);
        if (got == 0) return false;
        done += got;
    }
    return io_.stat_errors == err0;
}

void prefill_streamer::fill_residents(hbuf & b, uint32_t layer, bool from_ram) {
    b.residents.clear();
    b.vres.clear();
    b.in_vram.clear();
    if (from_ram && res_src_) res_src_(layer, b.residents);
    // VRAM residents only for a read that completes inside this prefill (the tier is stable then) and only with the
    // device staging; drop_vram_staging() forgets such a buffer when the prefill ends.
    if (from_ram && vram_src_ && dev_buft_ && dev_backend_) {
        vram_src_(layer, b.vres);
        if (!b.vres.empty()) {
            const uint32_t n_expert = mi_->hp().n_expert;
            b.in_vram.assign(n_expert, 0);
            for (const vram_slice & v : b.vres) if (v.expert < n_expert) b.in_vram[v.expert] = 1;
            std::vector<ram_slice> keep;
            for (const ram_slice & r : b.residents) if (r.expert >= n_expert || !b.in_vram[r.expert]) keep.push_back(r);
            b.residents.swap(keep);
        }
    }
}

void prefill_streamer::drop_vram_staging() {
    std::lock_guard<std::mutex> lk(m_);
    for (int i = 0; i < 2; i++) {
        hbuf & b = hb_[i];
        if (b.vres.empty()) continue;
        if (reading_ && want_buf_ == i) continue;   // cannot happen at a prefill's end (its last prefetch has no list)
        if (want_layer_ == b.layer && want_buf_ == i) want_layer_ = -1;   // a queued, unstarted job: cancel it
        b.layer = -1; b.ready = false; b.vres.clear(); b.in_vram.clear();
    }
    if (loaded_ != UINT32_MAX) loaded_ = UINT32_MAX;   // the device staging no longer matches any layer
}

prefill_streamer::hbuf * prefill_streamer::enqueue_locked(uint32_t layer, bool from_ram) {
    // Already staged or already the target of a queued/running read?
    for (auto & b : hb_)
        if (b.layer == (int32_t) layer) return &b;
    // A queued-but-unstarted job is superseded; untag its buffer.
    if (want_layer_ >= 0) hb_[want_buf_].layer = -1;
    // Never target the buffer a read is landing in; otherwise the caller is
    // done with the old front, so either remaining buffer is fair game.
    const int t = reading_ ? 1 - want_buf_ : 1 - front_;
    hb_[t].layer  = (int32_t) layer;
    hb_[t].ready  = false;
    hb_[t].failed = false;
    fill_residents(hb_[t], layer, from_ram);
    want_layer_ = (int32_t) layer;
    want_buf_   = t;
    cv_.notify_all();
    return &hb_[t];
}

void prefill_streamer::prefetch_layer(uint32_t layer, bool from_ram, int32_t keep) {
    if (!overlap_) return;
    std::lock_guard<std::mutex> lk(m_);
    if (stop_) return;
    if (pft_on()) fprintf(stderr, "[pft] t=%.0f main prefetch_layer(%u) called\n", pft_ms(), layer);
    if (hb_[0].layer == (int32_t) layer || hb_[1].layer == (int32_t) layer) return;
    int t;
    if (keep >= 0) {
        // Behind a running read: the buffer that does not hold `keep` (queued, landing or landed), and only when no
        // job is queued (one slot: a queued `keep` must start first).
        if (want_layer_ >= 0) return;
        if (hb_[0].layer == keep)      t = 1;
        else if (hb_[1].layer == keep) t = 0;
        else return;
        if (reading_ && want_buf_ == t) return;   // cannot happen: the read in flight is `keep`'s
    } else {
        // One speculative job at a time; a layer that is actually needed jumps the
        // queue via load_layer instead.
        if (want_layer_ >= 0 || reading_) return;
        t = 1 - front_;
    }
    hb_[t].layer  = (int32_t) layer;
    hb_[t].ready  = false;
    hb_[t].failed = false;
    fill_residents(hb_[t], layer, from_ram);
    want_layer_ = (int32_t) layer;
    want_buf_   = t;
    cv_.notify_all();
}

bool prefill_streamer::load_layer(uint32_t layer, std::string & err) {
    if (!ensure_device(err)) return false;
    if (layer == loaded_) return true;
    const auto t0 = std::chrono::steady_clock::now();
    if (pft_on()) fprintf(stderr, "[pft] t=%.0f main load_layer(%u) enter\n", pft_ms(), layer);

    int idx = 0;
    if (!overlap_) {
        hbuf & b = hb_[0];
        if (b.layer != (int32_t) layer || !b.ready) {
            b.layer = (int32_t) layer;
            b.ready = false;
            fill_residents(b, layer, true);
            if (!read_into(b, layer, err)) { b.layer = -1; return false; }
            b.ready = true;
        }
    } else {
        std::unique_lock<std::mutex> lk(m_);
        hbuf * b = enqueue_locked(layer, true);   // a load runs inside a prefill: the tier is stable
        idx = (int) (b - hb_);
        cv_.wait(lk, [&] { return (b->ready || b->failed) && b->layer == (int32_t) layer; });
        if (b->failed) { err = reader_err_; b->layer = -1; return false; }
        front_ = idx;
    }
    hbuf & b = hb_[idx];
    for (int q = 0; q < EXPERT_NPARTS; q++) {
        part_off_[q]  = b.part_off[q];
        part_pad_[q]  = b.part_pad[q];
        slice_[q]     = b.slice[q];
        part_type_[q] = b.ptype[q];
    }
    t_read += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    { static const bool tr = getenv("FTI_PF_TRACE") != nullptr;
      if (pft_on()) fprintf(stderr, "[pft] t=%.0f main load_layer(%u) got it\n", pft_ms(), layer);
      if (tr) fprintf(stderr, "[pftrace] layer %2u main waited %.1f ms\n", layer, 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()); }

    if (dev_buf_) {
        const uint32_t n_expert = mi_->hp().n_expert;
        // Each expert gets its own padded, 128-aligned slot, and the whole buffer
        // is cleared first.
        //
        // CUDA's MMQ kernels over-read past the final partial row of a quantised
        // tensor -- ffn_down is [640, 2560] and 640 % 512 = 128 -- which ggml
        // normally absorbs by padding every tensor's allocation. Aliasing experts
        // back to back gives them no padding, so the read runs into whatever
        // follows. Clearing ONCE at init is not enough, twice over: layers differ
        // in size (the one iq4_xs/q8_0 layer needs 1.78 GB, a plain layer 1.11),
        // and the padded stride differs per layer too, so both the tail and the
        // inter-expert gaps otherwise hold a previous layer's stale q8_0 bytes --
        // which decode as iq4_nl to NaN scales. Clear per load; a 1.8 GB device
        // memset is ~3 ms against a 12 s ubatch.
        const auto tu = std::chrono::steady_clock::now();
        size_t d = 0;
        for (int q = 0; q < EXPERT_NPARTS; q++) {
            dev_slice_[q] = dev_slot_bytes(slice_[q]);
            dev_off_[q]   = d;
            const size_t end = d + (size_t) (n_expert - 1) * dev_slice_[q] + slice_[q];
            if (end > dev_bytes_ || end + TAIL_CLEAR > dev_bytes_) {
                err = "prefill device staging too small: need " + std::to_string(end + TAIL_CLEAR) +
                      ", have " + std::to_string(dev_bytes_);
                return false;
            }
            // Zero the bytes past this part's last expert: MMQ over-reads the
            // final partial row (ffn_down is 640 wide, 640 % 512 = 128) and a
            // smaller layer's tail otherwise holds a bigger layer's stale bytes,
            // which decoded as another type give NaN scales. ggml's tensor
            // memset runs on the driver's per-thread stream and waits for it,
            // so it is complete before the asynchronous upload below is even
            // queued -- unlike a whole-buffer clear, which the compute stream
            // does not wait for. (A whole-buffer clear was the old code; that
            // race showed as a different first token in one run out of ~four.)
            ggml_backend_tensor_memset(xfer_, 0, end, TAIL_CLEAR);
            // One strided copy per part (cudaMemcpy2D underneath) instead of
            // 512 synchronous copies: 11 -> 22 GB/s from pageable memory,
            // 27 GB/s from the pinned staging. Same bytes, same layout.
            //
            // Queued on the DEVICE backend's stream, not the driver's
            // per-thread default stream: ggml's synchronous 2D copy returns
            // before the DMA has landed, and the compute stream does not wait
            // for the default stream, so the MoE could read a half-uploaded
            // layer (seen once in five runs as a different first token). On the
            // backend stream the copy is ordered after the previous MoE and
            // before the next one, and the host does not wait for it either.
            static const bool legacy_upload = getenv("FTI_LEGACY_UPLOAD") != nullptr;
            const uint8_t * src = b.p + part_off_[q] + part_pad_[q];
            if (!b.in_vram.empty()) {
                // FTI_PF_VRAM: only the runs of experts the tier does not hold; copy_from_vram() fills the rest.
                for (uint32_t e = 0; e < n_expert; ) {
                    if (b.in_vram[e]) { e++; continue; }
                    uint32_t e2 = e + 1;
                    while (e2 < n_expert && !b.in_vram[e2]) e2++;
                    const uint32_t n = e2 - e;
                    if (legacy_upload || !dev_backend_) {
                        for (uint32_t x = e; x < e2; x++)
                            ggml_backend_tensor_set(xfer_, src + (size_t) x * slice_[q], dev_off_[q] + (size_t) x * dev_slice_[q], slice_[q]);
                    } else if (dev_slice_[q] == slice_[q]) {
                        ggml_backend_tensor_set_async(dev_backend_, xfer_, src + (size_t) e * slice_[q],
                                dev_off_[q] + (size_t) e * dev_slice_[q], (size_t) n * slice_[q]);
                    } else {
                        ggml_backend_tensor_set_2d_async(dev_backend_, xfer_, src + (size_t) e * slice_[q],
                                dev_off_[q] + (size_t) e * dev_slice_[q], slice_[q], n, dev_slice_[q], slice_[q]);
                    }
                    e = e2;
                }
            } else if (legacy_upload || !dev_backend_) {
                for (uint32_t e = 0; e < n_expert; e++)
                    ggml_backend_tensor_set(xfer_, src + (size_t) e * slice_[q],
                            dev_off_[q] + (size_t) e * dev_slice_[q], slice_[q]);
            } else if (dev_slice_[q] == slice_[q]) {
                // Equal strides: one contiguous copy (backends without a 2D copy, e.g. SYCL, would loop n_expert copies).
                ggml_backend_tensor_set_async(dev_backend_, xfer_, src, dev_off_[q], (size_t) n_expert * slice_[q]);
            } else {
                ggml_backend_tensor_set_2d_async(dev_backend_, xfer_, src,
                        dev_off_[q], slice_[q], n_expert, dev_slice_[q], slice_[q]);
            }
            d += dev_slice_[q] * n_expert;
        }
        if (!b.vres.empty() && !copy_from_vram(b, err)) return false;
        t_upload += std::chrono::duration<double>(std::chrono::steady_clock::now() - tu).count();
        if (getenv("FTI_VERIFY_UPLOAD")) {
            // Byte-compare every expert slice in its padded device slot against
            // the host staging. Slow (1536 synchronous reads per layer); a
            // diagnostic, not a mode.
            if (dev_backend_) ggml_backend_synchronize(dev_backend_);
            std::vector<uint8_t> back;
            size_t bad = 0;
            for (int q = 0; q < EXPERT_NPARTS; q++) {
                back.resize(slice_[q]);
                for (uint32_t e = 0; e < n_expert; e++) {
                    ggml_backend_tensor_get(xfer_, back.data(), dev_off_[q] + (size_t) e * dev_slice_[q], slice_[q]);
                    const uint8_t * src = b.p + part_off_[q] + part_pad_[q] + (size_t) e * slice_[q];
                    if (memcmp(back.data(), src, slice_[q]) != 0) bad++;
                }
            }
            fprintf(stderr, "[upload] layer %2u mismatching slices=%zu of %u | slice=%zu/%zu/%zu pad=%zu/%zu/%zu\n",
                    layer, bad, 3 * n_expert, slice_[0], slice_[1], slice_[2],
                    part_pad_[0], part_pad_[1], part_pad_[2]);
            for (int q = 0; q < EXPERT_NPARTS; q++) {
                size_t worst_al = 4096;
                for (uint32_t e = 0; e < 512; e++) {
                    const uintptr_t a = (uintptr_t) part_ptr(e, (expert_part) q);
                    size_t al = 1; while (al < 4096 && (a % (al * 2)) == 0) al *= 2;
                    worst_al = std::min(worst_al, al);
                }
                fprintf(stderr, "          part %d: worst pointer alignment = %zu bytes\n", q, worst_al);
            }
        }
    }

    loaded_ = layer;
    return true;
}

// FTI_PF_VRAM: the VRAM tier's copy of each listed expert into its device staging slot, on the device stream after
// the uploads: one CPY per part, the tier's SOA layouts converted back to the file's (ggml-sycl patch 30), other
// types copied as they are. Same bytes as the read would have staged.
bool prefill_streamer::copy_from_vram(const hbuf & b, std::string & err) {
    const size_t n_nodes = b.vres.size() * EXPERT_NPARTS;
    // The graph's size bounds nodes and leafs alike: every CPY brings two leaf tensors (its source and destination).
    const size_t g_size = 2 * n_nodes + 16;
    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * (3 * n_nodes + 8) + ggml_graph_overhead_custom(g_size, false);
    ip.no_alloc = true;
    ggml_context * c = ggml_init(ip);
    if (!c) { err = "prefill: no context for the VRAM copies"; return false; }
    ggml_cgraph * g = ggml_new_graph_custom(c, g_size, false);
    for (const vram_slice & v : b.vres) {
        for (int q = 0; q < EXPERT_NPARTS; q++) {
            if (v.bytes[q] != slice_[q]) { ggml_free(c); err = "prefill: VRAM slice size differs from the file's"; return false; }
            const int64_t nel = (int64_t) (v.bytes[q] / ggml_type_size(v.type[q])) * ggml_blck_size(v.type[q]);
            if (nel != (int64_t) (slice_[q] / ggml_type_size(part_type_[q])) * ggml_blck_size(part_type_[q])) {
                ggml_free(c); err = "prefill: VRAM slice element count differs"; return false;
            }
            ggml_tensor * src = ggml_new_tensor_1d(c, v.type[q], nel);
            src->data = v.part[q]; src->buffer = v.buf;
            ggml_tensor * dst = ggml_new_tensor_1d(c, part_type_[q], nel);
            dst->data = dev_base_ + dev_off_[q] + (size_t) v.expert * dev_slice_[q]; dst->buffer = dev_buf_;
            ggml_tensor * cp = ggml_cpy(c, src, dst);
            cp->buffer = dev_buf_;
            ggml_build_forward_expand(g, cp);
        }
    }
    const bool ok = ggml_backend_graph_compute_async(dev_backend_, g) == GGML_STATUS_SUCCESS;
    ggml_free(c);
    if (!ok) { err = "prefill: VRAM copies failed"; return false; }
    return true;
}

const uint8_t * prefill_streamer::part_ptr(uint32_t e, expert_part part) const {
    if (dev_base_) return dev_base_ + dev_off_[part] + (size_t) e * dev_slice_[part];
    return hb_[front_].p + part_off_[part] + part_pad_[part] + (size_t) e * slice_[part];
}

const uint8_t * prefill_streamer::host_part_ptr(uint32_t e, expert_part part) const {
    return hb_[front_].p + part_off_[part] + part_pad_[part] + (size_t) e * slice_[part];
}

tier_view prefill_streamer::staged_tier() const {
    tier_view v;
    for (int q = 0; q < EXPERT_NPARTS; q++) {
        v.part[q]   = (uint8_t *) part_ptr(0, (expert_part) q);
        v.stride[q] = part_stride((expert_part) q);
        v.type[q]   = part_type_[q];
    }
    v.n_slots = mi_->hp().n_expert;
    v.buffer  = buffer();
    return v;
}

} // namespace fti
