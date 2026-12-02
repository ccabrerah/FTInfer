#pragma once
// Three-tier routed-expert cache.
//
// The model activates 10 of 512 experts on each of 48 layers, so one generated
// token touches 480 expert blocks -- about 1.05 GB of quantized weights out of
// a 55.8 GB expert set. At the 15 tok/s target that is ~15.8 GB/s of demand.
//
// Nothing holds 55.8 GB here, so the cache is what makes the target reachable:
//   T0  VRAM   ~4.7 GB free after the dense core, KV and vision  (~2,100 experts)
//   T1  RAM    ~19 GB                                            (~8,700 experts)
//   T2  NVMe   everything else, read at slice granularity over io_uring
//
// Routing is strongly skewed: a 23 GB page cache over 55.8 GB of experts was
// measured serving ~94% of activations, so a managed cache with frequency-based
// admission should do at least as well.
//
// Misses may optionally be served from a second, more aggressively quantized
// checkpoint (UD-IQ1_S): a cold expert then costs ~0.96 MB instead of ~2.18 MB.
// Quality loss is confined to rarely-routed experts. The handle reports the
// ggml_type actually obtained so the caller dequantizes correctly.

#include "fti_io.h"
#include "fti_model.h"

#include "ggml-backend.h"

#include <cstdint>
#include <string>
#include <vector>

namespace fti {

struct expert_handle {
    const uint8_t *       part[EXPERT_NPARTS] = {nullptr, nullptr, nullptr};
    ggml_type             type[EXPERT_NPARTS] = {GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32};
    // Which buffer `part` points into. The caller attaches this to the graph
    // tensor, and ggml_backend_sched then places the matmul on that device:
    // VRAM-resident experts compute on the GPU, RAM-resident ones on the CPU.
    ggml_backend_buffer_t buffer = nullptr;
    bool                  on_gpu = false;
    bool                  from_cold = false;
    // Slot index inside the tier `part` points into (VRAM tier when on_gpu,
    // RAM tier otherwise): the expert id a mul_mat_id over that tier wants.
    int32_t               slot = -1;
    // Promoted to VRAM by this very fetch: a graph that ran before the fetch
    // did not see it there, so the caller computes it separately (engine: the
    // late fold).
    bool                  late = false;
};

// One tier of one layer as three expert-major arrays, one per part, so that a
// single ggml_mul_mat_id over [n_embd, n_ff, n_slots] selects experts by slot.
// The VRAM tier is laid out this way natively (natural row stride, contiguous);
// the RAM arena keeps its interleaved gate|up|down blocks and is viewed with a
// per-slot byte stride, which the CPU kernels address in bytes.
// One expert's payloads in the RAM tier, for a reader that can take them
// instead of the file's bytes (the streamed prefill).
struct ram_slice { uint32_t expert; const uint8_t * part[EXPERT_NPARTS]; };
// One VRAM-resident expert's parts in the device tier, for a prefill that copies them on the device instead of
// reading them (FTI_PF_VRAM). type: the tier's (Q2_0_SOA / IQ4_NL_SOA / Q8_0_SOA, or the file's type); bytes: per part.
struct vram_slice { uint32_t expert; ggml_backend_buffer_t buf; uint8_t * part[EXPERT_NPARTS];
                    ggml_type type[EXPERT_NPARTS]; size_t bytes[EXPERT_NPARTS]; };

struct tier_view {
    uint8_t *             part[EXPERT_NPARTS]   = {nullptr, nullptr, nullptr};   // slot 0 of each part
    size_t                stride[EXPERT_NPARTS] = {0, 0, 0};                     // slot-to-slot, bytes
    ggml_type             type[EXPERT_NPARTS]   = {GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32};
    uint32_t              n_slots = 0;
    ggml_backend_buffer_t buffer  = nullptr;
};

struct expert_cache_stats {
    uint64_t lookups = 0, hits = 0, misses = 0;
    uint64_t bytes_from_disk = 0;
    // bytes_from_disk by where the read was issued: a decode fetch's misses, a deferred miss read synchronously, a prompt
    // batch's misses (fetch_batch), the speculative prefetch
    uint64_t bytes_disk_fetch = 0, bytes_disk_now = 0, bytes_disk_batch = 0, bytes_disk_pf = 0;
    uint64_t cold_tier_reads = 0;
    uint64_t evictions = 0;
    uint64_t gpu_hits = 0;      // served from the VRAM tier
    uint64_t promotions = 0;    // blocks copied RAM -> VRAM
    uint64_t pf_issued  = 0;    // blocks speculatively fetched
    uint64_t pf_used    = 0;    // of those, later actually requested
    uint64_t pf_wasted  = 0;    // evicted or replaced before use
    uint64_t ram_released = 0;  // RAM slots freed once the block reached VRAM
    // Exclusive tiers (config::exclusive): a promotion's VRAM victim read back into a free RAM slot.
    uint64_t swaps = 0;          // victims written back into RAM
    uint64_t swap_evictions = 0; // of those, the RAM slot taken from a resident (no free slot)
    uint64_t swap_dropped = 0;   // victims not kept: no RAM slot to take, or resident again by the settle
    uint64_t swap_converts = 0;  // RAM blocks turned from the device layout back to the file's for a CPU use
    uint64_t swap_cold = 0;      // always 0 (FTI_SWAP_MIN_EF dropped, see docs/dropped-features.md); kept for the server's stats
    // settle_promotions(): the stream sync (the promotion copies landing) and the host work after it, seconds;
    // and the bytes the promotions moved each way.
    double   t_settle_sync = 0, t_settle_finish = 0;
    uint64_t bytes_h2d = 0, bytes_d2h = 0;
    uint64_t d2d_swaps = 0, d2d_fallback = 0;   // FTI_PROMOTE_D2D: read-backs staged through the ring / done in place (ring busy)
    uint64_t upgrades   = 0;    // cold blocks refetched at full precision on reuse
    uint64_t batch_lookups = 0, batch_misses = 0;   // prompt-batch experts served without admission, and the ones read for it
    // FTI_LEND_RESTORE: after a streamed prefill, the lent layers' former VRAM residents read back from disk.
    uint64_t lend_restored = 0, lend_restore_bytes = 0;
    double   t_lend_restore = 0;
    uint64_t warm_admitted = 0; // blocks copied into the RAM tier from a prefill's staging
    uint64_t warm_promoted = 0; // of those, pushed on to VRAM
    double   t_warm     = 0;
    // Where the time inside a fetch actually goes.
    double   t_submit   = 0;    // building + submitting the reads
    double   t_promote  = 0;    // host->device copies warming the VRAM tier
    double   t_wait     = 0;    // blocked on completions
    double   t_wait_spec = 0, t_wait_demand = 0;   // of t_wait: on in-flight speculative reads a fetch needs, on its demand reads
    uint64_t n_bursts   = 0;    // fetch_begin calls that issued at least one read
    uint64_t n_reads    = 0;    // individual io_uring reads issued
    uint64_t bytes_read = 0;
    double   hit_rate() const { return lookups ? (double) hits / (double) lookups : 0.0; }
    double   gpu_rate() const { return lookups ? (double) gpu_hits / (double) lookups : 0.0; }
};

class expert_cache {
public:
    struct config {
        size_t ram_bytes      = 16ull << 30;  // T1 capacity
        // The MemAvailable clamp on ram_bytes: frac of MemAvailable minus
        // headroom (see clamp_to_available). Defaults match the historical
        // guard; raising frac trades the rest of the machine for hit rate.
        double ram_frac       = 0.60;
        size_t ram_headroom   = 3ull << 30;
        size_t vram_bytes     = 0;            // T0 capacity; 0 disables the GPU tier
        ggml_backend_buffer_type_t vram_buft = nullptr;
        // Pinned (cudaMallocHost) memory for the RAM arena, when the device
        // offers it. A host->device copy from pageable memory is staged through
        // the driver and blocks the caller even when issued "async"; from pinned
        // memory it is a DMA the copy engine runs on its own. Measured: a 2.18 MB
        // block takes 135 us pageable, 94 us pinned, and ~0 us of caller time
        // when pinned and asynchronous.
        ggml_backend_buffer_type_t host_buft = nullptr;
        // Backend whose stream the promotion copies are queued on. The engine
        // synchronises it once per layer anyway (the async GPU MoE settle), and
        // settle_promotions() is where the RAM slots are finally released.
        ggml_backend_t vram_backend = nullptr;
        bool async_promote = true;
        // Hand the VRAM tier's q2_0 parts to the kernels as GGML_TYPE_Q2_0_SOA (codes and scales in separate
        // aligned arrays; the backend reorders on upload). Taken only when the backend supports it.
        bool q2_soa = false;
        // The same for the iq4_nl parts (GGML_TYPE_IQ4_NL_SOA, ggml-sycl patch 17): an iq4_nl block has q2_0's byte
        // structure, so it takes the same layout. Taken only when the backend supports it.
        bool iq4_soa = false;
        // And the q8_0 parts (GGML_TYPE_Q8_0_SOA, ggml-sycl patch 31): a 2-byte scale and 32 code bytes per block.
        bool q8_soa = false;
        // FTI_PROMOTE_D2D (ggml-sycl patch 35, exclusive tiers): the victim's device bytes are copied device-to-device into
        // a staging ring on the compute queue (microseconds) before the upload overwrites the slot, and read back to the
        // RAM slot on a side queue beside the next layer's kernels, finished one layer later. The compute queue then
        // carries only the upload; before, it carried a read-back and an upload per promotion.
        bool promote_d2d = false;
        // Extra device bytes appended to the tier that the prefill streamer
        // borrows as its staging. During decode they hold expert slots like
        // the rest of the tier (the layers whose slots fall in that tail are
        // invalidated when a prefill starts and refilled afterwards), so the
        // 1.79 GB staging is no longer idle for the whole of generation.
        size_t lend_bytes = 0;
        // Device memory to leave alone when sizing the VRAM tier. The replayed
        // layer graphs each keep their own allocator and are created lazily on
        // the first decode token -- long after the tier has sized itself -- so
        // without a reservation the tier takes their memory and the first token
        // dies with a cudaMalloc failure. Measured need is well under this; the
        // slack also absorbs the per-call input arena, which grows with n_kv.
        size_t vram_reserve = 768ull << 20;
        bool   use_cold_tier  = true;         // serve misses from the IQ1_S checkpoint
        // Exclusive tiers: RAM holds what VRAM does not. A promotion swaps: the VRAM victim is read back into a free
        // RAM slot (an asynchronous device->host copy into the pinned arena, queued before the upload that
        // overwrites it), and the RAM slot the promoted expert leaves is freed at the next settle -- the next
        // swap's destination. The arena is split per layer by what that layer's VRAM tier does not hold.
        bool   exclusive = false;
        unsigned queue_depth  = 256;
        io_engine::backend io_backend = io_engine::backend::uring;
        // Bound the H2D traffic spent warming T0: one block is ~2.18 MB, so
        // unbounded promotion would cost more than it saves on the first tokens.
        uint32_t max_promotions_per_layer = 2;
        // Eviction samples this many slots and drops the coldest. Sampling keeps
        // it O(1); 8 was measurably worse than LFU-optimal, so widen it.
        uint32_t evict_samples = 16;
        // Which signal decides the victim. Routing drifts as the text evolves,
        // so long-run frequency alone ages badly; recency tracks the drift.
        enum class evict_policy { lru, lfu, hybrid } policy = evict_policy::lru;
        // Halve every expert counter after this many lookups, so an expert that
        // was hot early cannot pin a slot forever.
        uint64_t age_every = 1u << 16;
    };

    bool init(const model_index * hot, const model_index * cold,
              const config & cfg, std::string & err);
    void shutdown();

    // Blocking fetch of `n` experts on one layer. `out` must hold n handles.
    bool fetch(uint32_t layer, const uint32_t * expert_ids, uint32_t n, expert_handle * out);

    // Split form. fetch_begin() fills every handle and submits reads for the
    // misses without waiting for anything: `ready[i]` says whether expert i's
    // weights are valid now. An expert whose speculative read is still in
    // flight comes back with ready = false and no new read; fetch_end() waits
    // for those and for the demand reads. The caller computes the ready ones
    // while every read lands -- the engine keeps that exact by summing every
    // CPU expert once, in selection order, after both passes.
    bool fetch_begin(uint32_t layer, const uint32_t * expert_ids, uint32_t n,
                     expert_handle * out, bool * ready);
    bool fetch_end();
    // Wait only for the in-flight speculative reads the last fetch_begin found,
    // flipping their `ready` flags; the demand reads stay in flight.
    bool settle_pending(const uint32_t * expert_ids, uint32_t n, bool * ready);

    // --- speculative prefetch -------------------------------------------
    // Issue reads for one or more layers' *predicted* selections without
    // waiting. The reads then overlap the previous layer's MoE compute, so a
    // correct prediction is indistinguishable from a cache hit and the queue
    // stops draining to zero between layers. Passing two sets (L+1 and L+2)
    // widens the window: the L+2 reads get two layers of compute to land in.
    //
    // Completion is tracked per block, and fetch_begin(L) waits only for the
    // entries targeting layer L. Waiting for everything outstanding would put
    // the L+2 reads -- issued one MoE ago, almost never landed yet -- on L+1's
    // critical path, which measured as whole seconds of stall.
    // The VRAM residency of one layer as two tables indexed by expert id: the
    // tier slot (0 when absent) and a 1/0 mask -- what a graph needs to run the
    // resident experts by mul_mat_id without asking the host. vram_version()
    // changes whenever the tables would.
    uint64_t vram_version(uint32_t layer) const;
    void     vram_table(uint32_t layer, int32_t * slot, float * mask) const;

    struct pf_set {
        uint32_t         layer = 0;
        const uint32_t * ids   = nullptr;
        uint32_t         n     = 0;
    };
    void prefetch_begin(const pf_set * sets, uint32_t n_sets);
    // A prompt batch's experts, without touching the tiers' bookkeeping: resident
    // ones (VRAM, then RAM) are handed out as they are, the rest are read straight
    // into `bounce` (page-aligned, >= n * block_bytes(layer)), one block per miss.
    // No admission, no eviction, no frequency counts -- a prompt's experts are not
    // evidence about the decode that follows, and reading them into the RAM tier
    // used to churn it (hit rate 95 -> 87% measured).
    bool   fetch_batch(uint32_t layer, const uint32_t * expert_ids, uint32_t n, expert_handle * out,
                       uint8_t * bounce, size_t bounce_bytes);
    // fetch_batch in two halves, so a chunk's reads run while the previous chunk uploads and computes: begin hands out
    // the handles and submits the reads (as many as the engine takes now), end submits the rest and waits for all of
    // them. One batch in flight at a time; the handles' bytes are valid after end.
    bool   fetch_batch_begin(uint32_t layer, const uint32_t * expert_ids, uint32_t n, expert_handle * out,
                             uint8_t * bounce, size_t bounce_bytes);
    bool   fetch_batch_end();
    bool   fetch_batch_active() const { return fb_active_; }
    // The RAM tier's slot of a resident expert (valid, not cold), converted to the file layout, or -1. For the batched
    // prompt path's CPU share: computed from in place on the CPU while the layer's other experts are fetched, which
    // never evicts (fetch_batch), so the slot stays put until the layer is done.
    int32_t ram_slot_file(uint32_t layer, uint32_t expert);
    // Whether the VRAM or the RAM tier holds `expert` of `layer` now, without landing swaps or converting anything: the
    // batched prompt path's layer-ahead read takes what neither holds. A hint only; the layer re-checks when it runs.
    bool    resident_hint(uint32_t layer, uint32_t expert) const;
    void prefetch_begin(uint32_t layer, const uint32_t * expert_ids, uint32_t n) {
        pf_set s{layer, expert_ids, n};
        prefetch_begin(&s, 1);
    }
    void prefetch_settle();               // drain everything outstanding

    // Fire-and-forget prefetch used by the router-lookahead path. Reads land in
    // the cache; a later fetch() for the same experts then hits.
    void prefetch(uint32_t layer, const uint32_t * expert_ids, uint32_t n);

    // Pin a precomputed hot set (from fti-profile) so it is never evicted.
    void pin(const std::vector<uint32_t> & packed_keys);

    // Reads submitted by the last fetch_begin() and not yet waited for, or
    // speculative reads it found still in flight.
    bool has_inflight() const { return inflight_reqs_ > 0 || inflight_cold_reqs_ > 0 || !pending_.empty(); }
    // What the cache is blocked on right now, for a stall watchdog: 0 nothing,
    // 1 demand reads (fetch_end), 2 speculative reads (settle). Racy by design.
    int    wait_state() const { return wait_state_; }
    size_t pf_outstanding() const { return pf_reads_outstanding_; }   // speculative reads in flight
    // Promotions a fetch may make; a two-token step looks up ~1.7x the experts and gets a budget to match.
    void   set_max_promotions(uint32_t n) { cfg_.max_promotions_per_layer = n; }
    size_t wait_count() const { return wait_state_ == 1 ? inflight_reqs_ + inflight_cold_reqs_ : wait_state_ == 2 ? pf_reads_outstanding_ : 0; }

    // Wait for the asynchronous promotion copies queued since the last call and
    // release the RAM slots they read from. Until then those slots stay valid
    // and cannot be evicted, which is what makes the copy safe: nothing can
    // refill a block the copy engine may still be reading.
    void settle_promotions();
    // FTI_PROMOTE_D2D: the per-layer settle. The compute queue is synced (the uploads landed), the read-backs queued by
    // this layer's promotions go to the side queue without waiting, and the previous layer's finish (they had a layer
    // to land). Same as settle_promotions() when the mode is off.
    void settle_promotions_layer();
    // The same bookkeeping without the device sync, for a caller that knows every copy queued before has landed
    // (the split decode MoE: the next layer's routing event, recorded behind them on the in-order queue).
    void settle_promotions_landed();
    bool arena_pinned() const { return arena_pinned_; }
    // Every valid, hot block of `layer` in the RAM tier, with its payload pointers.
    // Main thread only; the pointers hold while nothing admits into that layer.
    void ram_resident_slices(uint32_t layer, std::vector<ram_slice> & out);
    // The VRAM-resident experts of `layer` (its tier present: not lent), valid ones only.
    void vram_resident_parts(uint32_t layer, std::vector<vram_slice> & out);

    // The VRAM tier is two parts: a permanent buffer and a dynamic one of
    // lend_bytes that holds expert slots during decode and is FREED for the
    // duration of a prefill, so the prefill's staging, batch buffers and graph
    // arenas can take that memory. lend_begin() invalidates those layers'
    // slots and frees the buffer; lend_end() allocates it again, empty, and
    // refills it from the RAM tier. Pointers into it change across that, so
    // tier_epoch() advances and graphs built against it must be rebuilt.
    // FTI_LEND_FIT=1: the dynamic part is one buffer per layer, and lend_begin(need) frees only as many layers
    // (the last ones first) as `need` bytes take; the others keep their VRAM tier through the prefill.
    size_t    lent_bytes() const { return extra_bytes_; }
    size_t    vram_extra_allocated() const { size_t n = 0; for (const lend_unit & u : lend_units_) if (u.buf) n += ggml_backend_buffer_get_size(u.buf); return n; }
    size_t    lent_now() const { size_t n = 0; for (const lend_unit & u : lend_units_) if (!u.buf) n += u.bytes; return n; }
    bool      any_lent() const { for (const lend_unit & u : lend_units_) if (!u.buf) return true; return false; }
    // FTI_LEND_RESTORE=1: run the restore a prefill left pending (the engine calls this before a decode-type
    // eval, so a prompt split into several passes restores once, after its last pass).
    void lend_restore_if_pending() { if (lend_restore_pending_ && !lend_units_.empty() && !any_lent()) { lend_restore_pending_ = false; lend_restore(); } }
    uint64_t  tier_epoch() const { return tier_epoch_; }
    // FTI_WARM_COUNTS=FILE (warm start): the per-expert use counts are saved there (at shutdown and every few minutes) and,
    // at the next start, loaded back; warm_start() then reads each layer's hottest experts into the tiers (VRAM first, then
    // RAM) before the first request, so the first thousand tokens do not pay a cold tier's misses. A missing or mismatched
    // file is ignored.
    bool      warm_counts_load(const std::string & path);
    void      warm_counts_save();
    void      warm_start(double budget_s);
    // FTI_TIER_CHECK=1 (diagnostic): every VRAM-resident expert read back and compared with the file (device layout -> file layout).
    void      tier_check(const char * when);
    void      lend_begin(size_t need = SIZE_MAX);   // need: bytes the caller will allocate (FTI_LEND_FIT); SIZE_MAX: all
    void      lend_end();

    // Tier layouts for the mul_mat_id MoE paths. n_slots == 0 when absent.
    tier_view gpu_tier(uint32_t layer) const;
    tier_view ram_tier(uint32_t layer) const;
    tier_view ram_tier_cold(uint32_t layer) const;   // the same slots seen with the cold file's types and payload offsets

    // Warm the tiers from a prefill. The streaming prefill bypasses the cache,
    // so generation after a prompt used to start cold (11.4 tok/s against 15+
    // warm). The prompt's own routing is the best predictor of what the next
    // tokens will route to: `items` lists experts most-useful-first (the last
    // tokens' picks, then earlier ones) with their use counts and pointers to
    // their three slices in host memory. The first n_vram are also pushed to
    // the VRAM tier. Copies run on several threads; promotions are the usual
    // asynchronous ones, settled by settle_promotions().
    struct warm_item {
        uint32_t        expert = 0;
        uint32_t        count  = 0;
        const uint8_t * part[EXPERT_NPARTS] = {nullptr, nullptr, nullptr};
    };
    void warm(uint32_t layer, const warm_item * items, uint32_t n, uint32_t n_vram);

    // A CPU backend buffer spanning the whole arena. Expert tensors in the graph
    // alias cached blocks through this instead of being copied: one expert is
    // 2.18 MB and a token touches 480 of them, so copying would add ~1 GB of
    // memory traffic per token -- as much as the weights themselves.
    ggml_backend_buffer_t arena_buffer() const { return arena_buf_; }
    ggml_backend_buffer_t vram_buffer()  const { return vram_buf_; }
    const io_engine &     io() const { return cold_ ? io_cold_ : io_hot_; }
    uint8_t *             arena()        const { return arena_; }

    const expert_cache_stats & stats() const { return st_; }
    // What the RAM tier holds right now (an instrument for the end-of-run print).
    struct census { uint64_t slots = 0, empty = 0, hot = 0, cold = 0, cold_hotw = 0, speculative = 0, inflight = 0, hotw_marked = 0; };
    census ram_census() const;
    size_t   capacity_experts() const { return total_slots_; }
    size_t   capacity_experts_gpu() const { return total_gslots_; }
    uint32_t block_bytes(uint32_t layer) const { return layer < blk_.size() ? blk_[layer].block_bytes : 0; }

    static uint32_t pack(uint32_t layer, uint32_t id) { return (layer << 16) | id; }

private:
    void settle_promotions_layer_impl(bool sync);
    // Per-layer slot pool. Every layer sees identical traffic (10 experts per
    // token), so each gets an equal *byte* share of the arena; slot counts then
    // differ because a few layers quantize ffn_down at Q8_0 and are bigger.
    struct layer_pool {
        uint32_t block_bytes = 0;     // gate+up+down, each padded for O_DIRECT
        uint32_t part_bytes[EXPERT_NPARTS] = {0, 0, 0};   // natural slice size of each part
        uint32_t part_off[EXPERT_NPARTS] = {0, 0, 0};   // offset of each part in a slot
        uint32_t part_pay[EXPERT_NPARTS] = {0, 0, 0};   // payload offset inside each part
        ggml_type part_type[EXPERT_NPARTS] = {GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32};
        // The cold checkpoint quantizes differently and its tensors sit at
        // different file offsets, so a slot filled from it needs its own types
        // and payload offsets. Without this a cold block is later served as a
        // hit and decoded with the hot types, which is silently catastrophic.
        ggml_type cold_type[EXPERT_NPARTS] = {GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32};
        uint32_t  cold_pay[EXPERT_NPARTS]  = {0, 0, 0};
        uint32_t n_slots = 0;
        uint8_t * base = nullptr;                  // arena_ + offset

        std::vector<uint16_t> slot_expert;         // expert id in slot, or 0xFFFF
        std::vector<uint8_t>  slot_valid;
        std::vector<uint8_t>  slot_cold;      // provenance: filled from the cold checkpoint
        std::vector<uint8_t>  slot_speculative; // admitted by a prediction, not yet used
        std::vector<uint8_t>  slot_pinned;
        // Exclusive tiers: the block is in the device layout (Q2_0_SOA / IQ4_NL_SOA / Q8_0_SOA parts as [codes][scales]), as
        // a swap read it back; to_file_layout() converts it before a CPU use, a promotion uploads it raw.
        std::vector<uint8_t>  slot_soa;
        std::vector<int32_t>  free_slots;          // released by swaps: the next swap's destinations
        std::vector<uint32_t> slot_freq;
        // Frequency belongs to the EXPERT, not the slot. Keeping it per-slot
        // destroyed the count on eviction and started every admission at 1, so
        // a freshly admitted block was almost always the next victim -- the
        // cache could not tell a one-off expert from a hot one it had just
        // re-admitted. 512 counters per layer is 98 KB for the whole model.
        std::vector<uint32_t> ef;
        // The same uses, never halved (saturating), carried across runs in the warm file: the warm start's ranking. ef
        // alone was halved every age_every lookups (~170 decode tokens), so after a long run about half the experts had
        // decayed to 0 and the warm start left the tiers part empty (10448 of 13649 VRAM slots, 236 of 5979 RAM slots).
        std::vector<uint32_t> lc;
        std::vector<uint64_t> slot_used;   // tick of last use, for recency
        std::vector<int32_t>  expert_slot;         // expert id -> slot, or -1
        // Whether this expert has ever been fetched. First touch may come from
        // the cold checkpoint; anything fetched again is worth full precision,
        // so the cold tier stays confined to the one-off tail it was meant for.
        std::vector<uint8_t>  seen;
        std::vector<uint8_t>  hotw;           // earned full precision at least once (a VRAM promotion candidate)

        // T0: device memory, but NOT the same layout. Three expert-major
        // arrays (gate, up, down) with the natural slice size as the slot
        // stride, so one mul_mat_id covers every VRAM-resident expert of the
        // layer. CUDA's mmvq derives the expert stride as nb[2]/type_size with
        // integer division, so the interleaved 2,176,000-byte block stride
        // (not a multiple of iq3_xxs's 98-byte block) would silently read the
        // wrong addresses; natural slices are whole rows of whole blocks.
        uint32_t              g_slots = 0;
        uint8_t *             g_part[EXPERT_NPARTS]       = {nullptr, nullptr, nullptr};
        uint32_t              g_part_bytes[EXPERT_NPARTS] = {0, 0, 0};
        bool                  g_in_lent = false;   // slots live in the dynamic (prefill-time freed) buffer
        bool                  g_lent    = false;   // ... and that buffer is gone right now
        ggml_backend_buffer_t g_buf     = nullptr; // the buffer the slot arrays live in
        size_t                g_off     = 0;       // offset of the first array within it
        std::vector<uint16_t> g_slot_expert;
        std::vector<uint8_t>  g_valid;
        std::vector<uint8_t>  g_cold;
        std::vector<uint32_t> g_freq;
        std::vector<uint64_t> g_used;      // tick of last use, for recency
        std::vector<uint64_t> g_used_fetch; // fetch_count_ of last use, for staleness
        std::vector<int32_t>  g_expert_slot;
        uint64_t              g_ver = 1;          // bumped on every residency change
    };

    // Copy one RAM slot's block into a device slot, evicting the coldest if needed (exclusive tiers: swapping).
    bool promote(layer_pool & lp, uint32_t expert_id, int32_t ram_slot);
    void fill_gpu_handle(const layer_pool & lp, uint32_t gslot, expert_handle & h) const;
    // The type the VRAM tier presents a part as: Q2_0_SOA for q2_0 when q2_soa is on, IQ4_NL_SOA for iq4_nl when
    // iq4_soa is on, Q8_0_SOA for q8_0 when q8_soa is on.
    ggml_type gpu_type(ggml_type t) const {
        if (q2_soa_  && t == GGML_TYPE_Q2_0)   return GGML_TYPE_Q2_0_SOA;
        if (iq4_soa_ && t == GGML_TYPE_IQ4_NL) return GGML_TYPE_IQ4_NL_SOA;
        if (q8_soa_  && t == GGML_TYPE_Q8_0)   return GGML_TYPE_Q8_0_SOA;
        return t;
    }
    static bool is_soa(ggml_type t) {
        return t == GGML_TYPE_Q2_0_SOA || t == GGML_TYPE_IQ4_NL_SOA || t == GGML_TYPE_Q8_0_SOA;
    }
    bool      q2_soa_ = false;
    bool      iq4_soa_ = false;
    bool      q8_soa_ = false;
    // FTI_PROMOTE_D2D (patch 33): the side backend the staged read-backs go to, and whether read-backs were queued
    // on it since its last sync.
    ggml_backend_t side_be_   = nullptr;
    bool           side_used_ = false;
    // FTI_PROMOTE_D2D (patch 35): the staging ring (device), its entries' state, and the copy entry point.
    using d2d_fn = void (*)(ggml_backend_t, void *, const void *, size_t);
    d2d_fn                 d2d_ = nullptr;
    ggml_backend_buffer_t  ring_buf_ = nullptr;
    uint8_t *              ring_base_ = nullptr;
    size_t                 ring_entry_ = 0;
    std::vector<uint8_t>   ring_busy_;
    uint32_t               ring_next_ = 0;
    int32_t                ring_take();
    void                   land_layer(uint32_t layer) { for (const pending_swap & sw : landing_) if (sw.layer == layer) { land_swaps(); return; } }   // before anything touches this layer's pool
    void                   land_swaps();         // sync the side queue; free the ring entries of landing_ and run the diagnostic check
    void                   issue_readbacks();   // queue the unissued ring read-backs on the side queue (the compute queue must be idle of their copies)
    void      lend_begin_impl(size_t need);
    void      lend_end_impl();

    int32_t  find_slot(layer_pool & lp, uint32_t expert_id) const;
    // Slots referenced by the fetch() call in progress. Every handle it has
    // already returned points into one of these, so none may be evicted until
    // the caller is done with them.
    std::vector<int32_t> live_;
    // Outstanding reads from fetch_begin(), waiting for fetch_end().
    size_t               inflight_reqs_ = 0;
    uint32_t             inflight_layer_ = 0;
    std::vector<int32_t> inflight_slots_;
    std::vector<uint32_t> inflight_experts_;
    size_t               inflight_cold_reqs_ = 0;   // of those, reads from the cold checkpoint (its own engine)
    // Experts of the fetch in progress whose speculative read had not landed at
    // fetch_begin: valid after fetch_end (or settle_pending).
    struct pending_spec { uint32_t expert; int32_t slot; };
    std::vector<pending_spec> pending_;
    bool read_block_now(layer_pool & lp, uint32_t layer, int32_t slot, uint32_t expert);   // a blocking full-precision read into a claimed slot
    volatile int         wait_state_ = 0;

    // Outstanding speculative reads, one entry per claimed block. The io tag is
    // the entry's index, so completions can be matched out of order and a block
    // goes valid the moment its last read lands -- independent of any other
    // entry. The table is append-only while reads are in flight (tags index it)
    // and compacted whenever it drains.
    struct pf_entry {
        uint32_t layer = 0, expert = 0;
        int32_t  slot  = -1;
        uint8_t  remaining = 0;    // reads still in flight for this block
    };
    std::vector<pf_entry> pf_pending_;
    size_t                pf_reads_outstanding_ = 0;
    void pf_reap(size_t min_complete);        // drain completions, mark blocks valid
    void prefetch_settle_layer(uint32_t layer);
    void prefetch_settle_for(uint32_t layer, const uint32_t * ids, uint32_t n);
    bool pf_layer_pending(uint32_t layer) const;
    // claim = false: only look. A claimed victim is about to be refilled, so its device-layout flag (slot_soa) is cleared;
    // a caller that may still decide not to refill (an admission check) must not claim, or the kept block's flag is lost
    // and its device-layout bytes are later used as the file's layout (NaN scales; a promotion converts them twice)
    int32_t  choose_victim(layer_pool & lp, bool claim = true);
    bool   would_promote(layer_pool & lp, uint32_t expert_id);   // promote()'s victim rule, without acting
    uint32_t n_hot_shards_ = 0;   // io_pf_ opens the hot shards then the cold ones
    uint8_t * slot_ptr(layer_pool & lp, uint32_t slot) const { return lp.base + (size_t) slot * lp.block_bytes; }
    void     fill_handle(const layer_pool & lp, uint32_t slot, expert_handle & h) const;

    const model_index * hot_ = nullptr;
    const model_index * cold_ = nullptr;
    io_engine io_hot_, io_cold_;
    std::vector<io_request> fb_reqs_;   // fetch_batch_begin's reads, reaped by fetch_batch_end
    size_t fb_submitted_ = 0, fb_reaped_ = 0;
    bool   fb_active_ = false;
    // Speculative reads get their own engine. Sharing one would let fetch_end()
    // drain the prefetch's completions -- reap() returns everything available,
    // not just what was asked for -- which both deadlocks the settle and marks
    // slots valid before their data has landed.
    io_engine io_pf_;
    config    cfg_;

    uint8_t *              arena_ = nullptr;
    size_t                 arena_bytes_ = 0;
    ggml_backend_buffer_t  arena_buf_ = nullptr;
    ggml_backend_buffer_t  arena_hostbuf_ = nullptr;   // owns arena_ when pinned
    host_block             arena_block_;               // owns arena_ when FTI_LOCK_HOST
    bool                   arena_pinned_ = false;
    bool                   last_promote_async_ = false;
    struct pending_rel { uint32_t layer, expert; int32_t slot; };
    std::vector<pending_rel> pending_release_;
    // Exclusive tiers: swaps waiting for the stream sync in settle_promotions(). from: the promoted expert's RAM
    // slot (freed); to: the slot the victim's bytes are landing in, or -1 (victim empty or dropped).
    struct pending_swap { uint32_t layer; uint32_t promoted; int32_t from; uint16_t victim; int32_t to; int32_t ring = -1; bool issued = false; bool mapped = false; };
    std::vector<pending_swap> pending_swaps_;
    std::vector<pending_swap> landing_;   // ring swaps already mapped whose read-back is queued: the ring entry frees (and the check runs) once the side queue is synced
    bool                      exclusive_ = false;
    bool swaps_in(const layer_pool &) const { return exclusive_; }
    void exclusive_split(uint32_t n_expert);        // re-split the arena by what each layer's VRAM tier does not hold
    void finish_swap(pending_swap & sw);          // after the sync: the RAM tier's map follows the bytes
    void release_slot(layer_pool & lp, int32_t s);
    void check_swap(const pending_swap & sw);       // FTI_SWAP_CHECK: the landed read-back against the file
    void to_file_layout(layer_pool & lp, uint32_t s);   // a block read back from VRAM, before a CPU use
    void soa_to_file(const layer_pool & lp, uint8_t * block);   // the device layout's parts -> the file's, in place
    std::vector<uint8_t> soa_scratch_;
    std::vector<layer_pool> blk_;
    size_t                 total_slots_ = 0;
    size_t                 total_gslots_ = 0;
    ggml_backend_buffer_t  vram_buf_ = nullptr;      // permanent part of the tier
    struct lend_unit { ggml_backend_buffer_t buf = nullptr; size_t bytes = 0; uint32_t il0 = 0, il1 = 0; };
    std::vector<lend_unit> lend_units_;              // the dynamic part (layers [il0, il1) each); buf null while lent
    size_t                 extra_bytes_ = 0;
    // FTI_LEND_RESTORE=1: per lent layer, the experts its VRAM tier held when a prefill borrowed it, hottest first;
    // lend_end() reads them back into the tier (time budget FTI_LEND_RESTORE_MS, default 3000).
    std::vector<std::vector<uint16_t>> lend_saved_;
    std::vector<uint8_t> lend_saved_taken_;   // per layer: its list was taken (a later pass does not retake it)
    bool lend_restore_pending_ = false;
    void lend_restore(double budget_s = -1);
    // A batched read into RAM victims in two halves (prefetch() is both): start claims the slots and submits, finish
    // submits the rest, reaps and marks the slots valid. The restore overlaps the next batch's reads with this one's uploads.
    struct sync_read { uint32_t layer = 0; std::vector<int32_t> claimed; std::vector<io_request> reqs; size_t sub = 0; bool failed = false; };
    void prefetch_start(uint32_t layer, const uint32_t * expert_ids, uint32_t n, sync_read & r);
    void prefetch_finish(sync_read & r);
    std::string  warm_path_;
    std::chrono::steady_clock::time_point warm_saved_ = std::chrono::steady_clock::now();
    std::vector<std::vector<uint16_t>> warm_lists_;   // per layer: experts by saved count, hottest first
    uint64_t               tier_epoch_ = 0;
    ggml_context *         xfer_ctx_ = nullptr;
    ggml_tensor *          xfer_     = nullptr;   // scratch handle for H2D copies
    uint64_t               tick_ = 0;
    uint64_t               fetch_epoch_ = 0;   // tick_ at the start of the current fetch
    uint64_t               fetch_count_ = 0;   // fetch_begin calls so far (48 per decoded token)
    uint64_t               ef_ticks_ = 0;   // lookups since the last halving
    expert_cache_stats     st_;
};

} // namespace fti
