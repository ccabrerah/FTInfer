#pragma once
// Bulk expert streamer for prefill.
//
// Prefill is not a caching workload. With T tokens in a micro-batch the distinct
// experts per layer is ~512*(1-(1-10/512)^T) -- at T=256 that is 509 of 512 -- so
// essentially the whole expert tensor is needed, once, and then never again until
// the next micro-batch. Faulting it in 4 KiB at a time through mmap measures
// 0.13 GB/s. Reading the same bytes contiguously in 16 MB chunks measures 7.0-9.7.
//
// So: host staging filled by a handful of large sequential reads, and the MoE
// graph's expert tensors point into it (or into its device mirror). The decode
// cache is left completely alone.
//
// With overlap on there are two host staging buffers and a reader thread: while
// layer L uploads and computes out of one buffer, layer L+1's read streams into
// the other. The read is most of a prefill layer's wall time, so hiding it is
// worth the second buffer -- which is allocated up front, before the expert RAM
// tier sizes itself, so the memory guard accounts for it.

#include "fti_expert_cache.h"
#include "fti_io.h"
#include "fti_model.h"

#include "ggml-backend.h"

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace fti {

// Reads the streamer keeps in flight while sweeping a layer's experts. The
// io_engine has to be able to hold this many at once, which is a different
// number from the worker count and used to be confused with it.
static constexpr size_t PREFILL_READ_WINDOW = 32;

class prefill_streamer {
public:
    ~prefill_streamer();
    prefill_streamer() = default;
    prefill_streamer(const prefill_streamer &) = delete;
    prefill_streamer & operator=(const prefill_streamer &) = delete;

    // `dev_buft` is optional. When present the staged experts are uploaded to
    // the device and the MoE runs there: prefill gives every expert ~T*10/512
    // tokens of work, so the matmuls are wide and the GPU wins by orders of
    // magnitude over the CPU dequant path. The upload is ~1.5 GB per layer at
    // ~25 GB/s, far cheaper than the CPU compute it replaces.
    // `overlap` enables the second staging buffer and the reader thread.
    // `dev_backend` (optional, with dev_buft) is the backend whose stream the
    // upload is queued on. Queued there it is ordered by construction: after
    // the previous layer's MoE that read the staging, before the next one that
    // needs it, with no host-side wait at all.
    bool init(const model_index * mi, unsigned io_workers, bool io_threads,
              ggml_backend_buffer_type_t dev_buft, ggml_backend_t dev_backend,
              bool overlap, std::string & err);

    // Device bytes the staging needs for this model (the largest layer + slack).
    static size_t device_bytes_for(const model_index * mi);
    // The first host staging buffer, idle between prefills: a page-aligned, pinned
    // bounce area other readers may borrow while no prefill runs.
    uint8_t * host_scratch(size_t & bytes) const { bytes = hb_[0].p ? stage_bytes_ : 0; return hb_[0].p; }
    // The same, for a borrower that writes it (the cache-batched prompt path's bounce): waits out a read landing in it,
    // cancels one queued for it and forgets the layer it held. Without this, the wrap-around read of layer 0 at the end
    // of a streamed prefill could stay tagged as staged after a short prompt overwrote it, and the next long prompt's
    // layer 0 would compute on the bounce's bytes.
    uint8_t * borrow_scratch(size_t & bytes);

    // Layer-ahead reads for the cache-batched prompt path (FTI_CB_AHEAD): the listed experts of `layer` read from the
    // file on the reader thread, into region layer % 2 of the second host staging (borrowed like the first), at most
    // ahead_capacity(layer) of them. Started at the beginning of the layer before, so the disk keeps streaming through
    // the dense work, the routing and the GPU's last chunk. The region of `layer` must no longer be read from (its
    // previous layer's uploads done). False if there is no second staging.
    bool     ahead_start(uint32_t layer, const std::vector<uint32_t> & experts);
    // Where each expert of `layer`'s ahead read lands (idx[e] = its place, or -1), without waiting; false if none.
    bool     ahead_list(uint32_t layer, std::vector<int32_t> & idx) const;
    // Waits for `layer`'s ahead read; false if none was started for it or it failed.
    bool     ahead_wait(uint32_t layer);
    // Part `part` of the expert at place k of `layer`'s ahead read (valid once ahead_wait returned true).
    const uint8_t * ahead_part(uint32_t layer, int32_t k, expert_part part) const;
    // End of a batch: waits for a running ahead read, drops a queued one, forgets both regions.
    void     ahead_finish();
    double   t_ahead_wait = 0;      // caller-visible wait for ahead reads
    uint64_t bytes_ahead = 0;       // expert bytes the ahead reads asked for
    // The device staging is allocated on the first load_layer() after init or
    // release_device(), and release_device() frees it: it only needs to exist
    // while a prefill runs, and the expert VRAM tier has the memory otherwise.
    void release_device();

    // Make `layer` current: wait for its read (started here if it was not
    // prefetched), then mirror it into the device staging if one exists.
    bool load_layer(uint32_t layer, std::string & err);

    // Start reading `layer` into the spare buffer on the reader thread. No-op
    // if it is already staged, already being read, or overlap is off.
    // `from_ram`: take the slices the RAM tier holds from it instead of the file
    // (only for a read that completes inside this prefill: the tier is stable
    // then; the wrap-around read of layer 0 for the next turn outlives it).
    // `keep` >= 0: queue it even while a read is running, into the buffer that does not hold layer `keep` (the one
    // the caller still needs); used to start layer L+1's read at the beginning of layer L, so the disk goes straight on
    // to it instead of waiting for L's upload. No-op if a job is already queued or no buffer holds `keep`.
    void prefetch_layer(uint32_t layer, bool from_ram = false, int32_t keep = -1);
    // Who answers "what does the RAM tier hold of this layer" (main thread).
    using resident_source = std::function<void(uint32_t layer, std::vector<ram_slice> &)>;
    void set_resident_source(resident_source f) { res_src_ = std::move(f); }
    // FTI_PF_VRAM: who answers "what does the VRAM tier hold of this layer". Those experts are neither read nor
    // uploaded; load_layer() copies them from the tier into the device staging on the device (ggml-sycl patch 30
    // converts the SOA layouts back to the file's). Device staging only.
    using vram_source = std::function<void(uint32_t layer, std::vector<vram_slice> &)>;
    void set_vram_source(vram_source f) { vram_src_ = std::move(f); }
    // At the end of a prefill: forget staged layers whose VRAM list may no longer match the tier.
    void drop_vram_staging();

    // Where expert `e`'s part landed. Valid until the next load_layer().
    const uint8_t * part_ptr(uint32_t e, expert_part part) const;
    // The same slice in the HOST staging (for the cache warm-up after a layer).
    const uint8_t * host_part_ptr(uint32_t e, expert_part part) const;
    // Slot-to-slot stride of part `part` where part_ptr points (device or host).
    size_t          part_stride(expert_part part) const { return dev_base_ ? dev_slice_[part] : slice_[part]; }
    // The staged layer as one tier view: [.., .., n_expert] per part.
    tier_view       staged_tier() const;
    ggml_type       part_type(expert_part part) const { return part_type_[part]; }
    // Staging wrapped as a CPU buffer, so graph tensors can alias it.
    ggml_backend_buffer_t buffer() const { return dev_buf_ ? dev_buf_ : hb_[front_].buf; }
    bool                  on_device() const { return dev_buft_ != nullptr; }
    uint32_t        layer_loaded() const { return loaded_; }

    double   t_read = 0;      // caller-visible wait for reads (hidden reads cost ~0)
    double   t_upload = 0;
    uint64_t bytes_read = 0;
    uint64_t bytes_from_ram = 0;   // expert bytes copied from the RAM tier instead of read
    uint64_t bytes_from_vram = 0;  // expert bytes copied from the VRAM tier on the device (FTI_PF_VRAM)

private:
    // One host staging buffer plus the layer it holds. The per-part layout
    // depends on the layer (spans and quant types differ), so it lives with
    // the buffer the read filled.
    struct hbuf {
        uint8_t *             p     = nullptr;
        ggml_backend_buffer_t buf   = nullptr;   // ggml wrapper over p
        // When the device has a host (pinned) buffer type, p comes from it so
        // the H2D upload is a real DMA at PCIe speed instead of a staged copy
        // through the driver's bounce buffer. Null when p is a plain dio_alloc.
        ggml_backend_buffer_t pinned = nullptr;
        host_block            locked;            // FTI_LOCK_HOST: p is anonymous, locked, driver-registered
        int32_t               layer = -1;        // what the buffer holds / is receiving
        bool                  ready = false;     // read complete
        bool                  failed = false;
        size_t    part_off[EXPERT_NPARTS] = {0, 0, 0};
        size_t    part_pad[EXPERT_NPARTS] = {0, 0, 0};
        size_t    slice[EXPERT_NPARTS]    = {0, 0, 0};
        ggml_type ptype[EXPERT_NPARTS]    = {GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32};
        std::vector<ram_slice> residents;        // what to copy from the RAM tier (set before the read starts)
        std::vector<vram_slice> vres;            // FTI_PF_VRAM: what to copy from the VRAM tier (device side, at load)
        std::vector<uint8_t>    in_vram;         // per expert: in vres (neither read nor uploaded)
    };

    // The actual read: fills b's data and layout for `layer`. Reader thread
    // only (the io engine is not shared between threads).
    bool read_into(hbuf & b, uint32_t layer, std::string & err);
    void reader_loop();
    // Queue `layer` for the reader and return the buffer it will land in, or
    // nullptr if it is already staged or in flight. Caller holds m_.
    hbuf * enqueue_locked(uint32_t layer, bool from_ram);
    void   fill_residents(hbuf & b, uint32_t layer, bool from_ram);
    resident_source res_src_;
    vram_source     vram_src_;
    bool copy_from_vram(const hbuf & b, std::string & err);

    struct ahead_region {
        int32_t               layer = -1;
        bool                  queued = false, ready = false, failed = false;
        std::vector<uint32_t> experts;                       // place k -> expert
        std::vector<int32_t>  idx;                           // expert -> place k, or -1
        std::vector<uint32_t> pad;                           // [k * EXPERT_NPARTS + q]: payload offset in its aligned read
        size_t                slot = 0;                      // bytes per place
        size_t                qoff[EXPERT_NPARTS] = {0, 0, 0};
        uint8_t *             base = nullptr;
        double                t_read = 0;                    // FTI_CB_AHEAD_TRACE
        std::chrono::steady_clock::time_point t_done{};
    };
    ahead_region ar_[2];
    std::vector<int> ahead_q_;      // regions queued for the reader, in order
    int          ahead_running_ = -1;
    bool read_ahead(ahead_region & r);   // reader thread
    void wait_buffer_idle_locked(std::unique_lock<std::mutex> & lk, int buf);   // no regular read landing in / queued for it

    const model_index * mi_ = nullptr;
    io_engine           io_;
    size_t    stage_bytes_ = 0;
    hbuf      hb_[2];
    int       front_ = 0;
    bool      overlap_ = false;

    std::thread             reader_;
    std::mutex              m_;
    std::condition_variable cv_;      // reader wakes on work, caller on ready
    int32_t   want_layer_ = -1;       // pending job for the reader
    int       want_buf_   = 0;
    bool      reading_    = false;
    bool      stop_       = false;
    std::string reader_err_;

    // Layout of the *current* front buffer, copied out on load_layer so the
    // hot accessors stay branch-free.
    size_t   part_off_[EXPERT_NPARTS] = {0, 0, 0};
    size_t   part_pad_[EXPERT_NPARTS] = {0, 0, 0};
    size_t   slice_[EXPERT_NPARTS]    = {0, 0, 0};
    // Device layout is NOT the host layout. ggml's CUDA buffer type pads every
    // quantised tensor by MATRIX_ROW_PADDING and aligns to 128; aliasing experts
    // back to back violates both, and the MMQ kernels read past the end of the
    // last expert's last row. Give each expert its own padded, aligned slot.
    size_t   dev_slice_[EXPERT_NPARTS] = {0, 0, 0};
    size_t   dev_off_[EXPERT_NPARTS]   = {0, 0, 0};
    size_t   dev_bytes_ = 0;
    ggml_type part_type_[EXPERT_NPARTS] = {GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32};
    ggml_backend_buffer_t dev_buf_ = nullptr;
    ggml_backend_buffer_type_t dev_buft_ = nullptr;
    ggml_backend_t        dev_backend_ = nullptr;
    bool ensure_device(std::string & err);
    uint8_t *             dev_base_ = nullptr;
    ggml_context *        xfer_ctx_ = nullptr;
    ggml_tensor *         xfer_ = nullptr;
    uint32_t loaded_ = UINT32_MAX;
    bool     host_pinned_ = false;
};

} // namespace fti
