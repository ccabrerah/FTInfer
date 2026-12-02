# Parameters: command-line flags and environment variables

Everything the engine, its tools and the patched ggml-sycl backend read, in one place. The B70 column says what
`scripts/b70/fti-b70.sh` (the production configuration, [B70-config.md](B70-config.md)) sets; blank means the
default. Rules that hold throughout:

- **Flags**: a repeated flag takes its last value, so a supervisor can append overrides to the launcher's.
- **Environment variables are read once, at first use** (most at startup): set them before the process starts.
- **Switches** (`=1`) are on when set to anything unless the table gives values; the ggml-sycl ones are off unless set
  and change nothing when off. "Diagnostic" and "A/B" entries exist for measurement, not for production.

Keeping this file current: every flag is parsed in `tools/fti_server.cpp` / `tools/fti_gen.cpp` (`a == "--..."`),
every variable is a `getenv("...")` in `src/`, `tools/` or `patches/ggml-sycl/`; a new one gets a row here in the same
commit.

## 1. `fti-server` flags

`fti-server <shard.gguf> [options]` -- OpenAI and Anthropic APIs on one engine.

| Flag | Default | B70 | What it does |
|---|---|---|---|
| `--host HOST` | 127.0.0.1 | | Bind address. |
| `--port N` | 8080 | | Port. |
| `--alias NAME` | qwen3.8-flash-next | set | Model id reported by `/v1/models`. |
| `--mmproj PATH` | off | set by the deployment | Vision projector GGUF: enables image input. Runs on the CPU (no VRAM): a 1400x1000 screenshot ~15 s, 320x240 ~0.3 s. |
| `--vision-threads N` | `--threads` | | Threads for the image encode. |
| `--ctx N` | 32768 | 131072 | Context length. |
| `--kv f16\|q8_0` | q8_0 | q8_0 | KV cache type. |
| `--batch N` | 4096 | 16384 | Tokens per prefill pass (one expert sweep per pass). Also the time-sharing yield granularity of a prefill. |
| `--prefill-chunk N` | 2048 | 6144 | Tokens per attention chunk inside a pass (bounds the graph arena). |
| `--ubatch-kv M` | 48 | | Cap on n_kv x chunk tokens, in millions (bounds the per-call input arena at long contexts). |
| `--prefill-decode-max N` | 512 | | Prompts up to N new tokens take the cache-batched path (experts through the tiers) instead of the full sweep, while tokens x context stays under 12M. |
| `--no-prefill-overlap` | overlap on | | One prefill staging buffer instead of two: saves ~1.8 GB of RAM, loses the read/compute overlap. |
| `--ram GB` | 8 | 8 (deployments raise it) | Expert RAM tier size. |
| `--ram-frac F` | 0.75 | | MemAvailable share the RAM tier may take (a backstop on `--ram`). |
| `--vram GB` | 12 | 25, 24 with `--mtp` | Expert VRAM tier size (self-tunes down to what the device can spare; 0 disables). |
| `--reserve MB` | auto (sized from `--batch`) | 2048 | VRAM left free after the tier is sized, for the prefill arenas and graph allocators. |
| `--threads N` | 8 | | CPU threads (CPU-computed experts, vision). |
| `--cpu` | GPU | | Run on the CPU only. |
| `--state-host none\|idx\|kv,idx` | none | | Attention state in pinned host memory; its VRAM goes to the expert tier. Costs ~0.35 ms/token (idx) or ~2 ms/token (kv,idx) of PCIe reads. |
| `--no-qsa` | QSA on | | Dense attention instead of the sparse (QSA) path. |
| `--indexer-top-k N` | the GGUF's (2048) | | Cells each query attends to. 0 keeps the checkpoint's value; past ~150K context 4096 is the upstream recommendation. |
| `--think LEVEL` | xhigh | | Default reasoning effort: xhigh, medium, low, off. |
| `--think-budget N` | 0 (unlimited) | | Most reasoning tokens per answer; also `POST /props {"reasoning_budget": N}` or per request. |
| `--prefix-cache GB` | 0 (off) | 3 (deployments 5) | Host memory for checkpoints of conversations switched away from, so alternating clients do not re-prefill. ~16 KB/token at q8_0 + ~118 MB per entry. Time sharing parks requests here too. |
| `--prefix-cache-min N` | 1024 | | Shorter sequences are not saved. |
| `--prefix-cache-boundary N` | 4096 | | Also checkpoint a chat prompt at the end of its history (before the assistant opener) when at least N tokens; 0 = off. |
| `--timeshare N` | 0 (off) | set by the deployment | Time-share the engine between up to N open requests; request N+1 gets 503. One runs per quantum, then parks (at a decode step or between prefill passes) for an open request whose session used the engine less lately. Needs `--prefix-cache`. |
| `--quantum S` | 30 | | Seconds a request holds the engine before it may yield. |
| `--linger S` | 1 | | After a request completes, seconds its session's next request goes first (and continues that session's quantum). |
| `--mtp PATH` | off | from `FTI_B70_MTP` | The draft head (nextn GGUF): each step carries its draft, verified by the trunk (exact). |
| `--mtp-drafts N` | 1 | 1 | Most head drafts per step (1-3). |
| `--lookup-drafts N` | 0 (off) | | With `--mtp`: prompt-lookup drafts (0-3) when the reply copies its context; each draft beyond `--mtp-drafts` adds a ~76 MB rollback snapshot. |
| `--spec-ahead N` | 1 | | Layers ahead the expert predictor looks (1 or 2). |
| `--spec-depth N` | 0 (off) | | Predicted experts prefetched per layer (the next-layer predictor: its router matvec and top-k in every decode layer graph). Off since 2026-12-01: on the Swift IQ3_XXS model decode was 3-5% faster without it, and its reads did not lower the decode I/O wait. |
| `--spec-depth2 N` | 4 | | Prefetch depth for the L+2 prediction (with `--spec-ahead 2`). |
| `--spec-margin F` | 0 (off) | | Skip a predicted read whose router-logit margin from the routing cut-off is below F. |
| `--spec-gate-inflight N` | 0 (always) | | Apply `--spec-margin` only while at least N speculative reads are in flight. |
| `--spec-block` / `--spec-block-layers L` | off | | Predict layer L+1's routing by running its token mixer inside layer L's graph (all layers, or a list like `1,2,5-9`). Experiment. |
| `--predictor PATH` | the next router | | Learned routing predictor file (`scripts/train_predictor.py`). |
| `--gate-drop F` | 0 (off) | | Decode only: drop routed experts whose normalised gate is below F and renormalise. An approximation (price it with replay NLL). |
| `--skip-miss` | off | | Decode without waiting for expert misses (the token uses the resident experts, gates renormalised). An approximation; disables drafts. |

Per request (not flags): `reasoning_effort`, `reasoning_budget`, `max_tokens`, `temperature` and the sampler fields,
`stop`, `tools` / `tool_choice`, `stream`, `timings_per_token` (live tok/s per chunk). `X-Session-Id` (header), `user`
or Anthropic `metadata.user_id` name the session for time sharing; without them the conversation's opening does.
`GET/POST /props` changes the defaults at runtime (reasoning effort, max tokens, sampling presets, `dump_requests`).

## 2. `scripts/b70/fti-b70.sh` (the B70 launcher)

Execs `fti-server` with the B70 flags above and exports the switches marked in sections 4-6. Its inputs:

| Variable | Default | What it is |
|---|---|---|
| `FTI_B70_GSQ` | required | Directory with the GSQ-RCO Q2_0 shards (the stock model; its first shard gives the tokenizer). |
| `FTI_B70_HEAD` | the stock first shard | An overlay head (`scripts/b70/build-overlay.sh`) to load instead. |
| `FTI_B70_LLAMA` | `$HOME/src/llama-b70` | The patched ggml tree (`scripts/b70/build-llama-sycl.sh`); its `build-sycl/bin` is the backend dir. |
| `FTI_B70_MTP` | unset | The MTP draft head. When set: `--vram 24 --mtp ... --mtp-drafts 1`, `FTI_MTP_EXPERTS_VRAM=1`, `FTI_NO_SPEC_L0=1`. |
| `FTI_B70_DRAFT_VOCAB` | unset | With `FTI_B70_MTP`: the token ids the head may draft (`FTI_MTP_DRAFT_VOCAB`). |
| `ONEAPI` | `/opt/intel/oneapi/setvars.sh` | oneAPI environment script. |

Extra arguments are appended to the server's command line (later values win).

## 3. `fti-gen` flags (benchmark and test tool)

`fti-gen <shard.gguf> [options]`: one prompt, then a decode or a replay; prints rates, tier statistics and, with
`--ppl`, the replay NLL. Shares the engine flags of section 1 (`--ctx --kv --batch --prefill-chunk --ubatch-kv
--prefill-decode-max --no-prefill-overlap --ram --ram-frac --vram --reserve --threads --cpu --state-host --no-qsa
--indexer-top-k --spec-* --predictor --gate-drop --skip-miss --mtp --mtp-drafts`); `--vram-reserve MB` is its name for
`--reserve`. Its own:

| Flag | What it does |
|---|---|
| `--prompt TEXT` / `--prompt-file F` | The prompt, as text or as a file of token ids. |
| `--gen N` | Tokens to decode. |
| `--replay-file F` | Feed these token ids instead of sampling (teacher forcing); with `--ppl`, report their NLL. |
| `--ppl` | Replay NLL per token (`FTI_PPL_VERBOSE=1` prints each). |
| `--save-replay F` | Save the generated ids (for a later `--replay-file`, or to compare runs). |
| `--io-threads N` / `--io-uring` | Expert reads on N worker threads (default 16) / through io_uring instead. |
| `--no-reuse` | Rebuild the layer graphs every token instead of replaying them. |
| `--no-speculate` | No expert prefetch. |
| `--promote N` | VRAM promotions per layer per token (default 2). |
| `--evict lru\|lfu\|hybrid` | Expert-cache eviction policy (default lru). |
| `--prefill-cpu` / `--prefill-gpu` | Prefill MoE on the CPU / GPU (default GPU). |
| `--cold F` | A second, colder expert file as an extra tier. |
| `--pair-test`, `--multi-test K` | Decode the replay 2 / K tokens per step (verify-step correctness). |
| `--rollback-test` | Feed a wrong draft (`FTI_RB_AT`, `FTI_RB_WRONG`) and check the rollback. |
| `--ckpt-test F` | Checkpoint, run another prompt (F), restore, and check the restored sequence matches. |

## 4. Engine environment variables (`FTI_*`)

### Production configuration

| Variable | Values | B70 | What it does |
|---|---|---|---|
| `FTI_GGML_BACKENDS` | dir | set | Where the ggml backend modules are (overrides the built-in path). |
| `FTI_REQUIRE_GPU` | 1 | 1 | Fail instead of silently running on the CPU when no GPU backend loads. |
| `FTI_VOCAB_MODEL` | GGUF path | stock shard | Take the tokenizer from another GGUF of the same model (overlay heads carry none). |
| `FTI_LOCK_HOST` | 1 / 0 | 1 | Lock host buffers (RAM tier, prefill staging) and register them with the driver. Needs the memlock limit raised. |
| `FTI_DEV_MASK` | 1 | 1 | Build the prefill attention mask on the device. |
| `FTI_QSA_PACK` | 1 | 1 | Pack the QSA block tables into one upload per chunk. |
| `FTI_Q2_SOA` | 1 | 1 | VRAM tier's q2_0 experts in the SOA layout (needs ggml-sycl patch 09). |
| `FTI_IQ4_SOA` | 1 | 1 | VRAM tier's iq4_nl experts in the SOA layout (patch 17). |
| `FTI_Q8_SOA` | 1 | 1 | VRAM tier's q8_0 experts in the SOA layout, read by patch 31's one-token MoE matvec (overlay v4's five Q8_0 expert-down layers: 2.15 -> 0.77 ms per verify step). |
| `FTI_PREDICT_CUR2` | 1 | 1 | Predict layer L+1's routing from this layer's FFN-mix input through L+1's router (cheaper, as accurate). |
| `FTI_RAM_EXCLUSIVE` | 1 / 0 | 1 (launcher) | Exclusive expert tiers: RAM holds what VRAM does not; a promotion reads the VRAM victim back into RAM. Without it the RAM tier mirrors VRAM residents. The engine treats any value as on; the launcher maps 0 to unset. |
| `FTI_LEND_RESTORE` | 1 | 1 | After a streamed prompt (or an image's projector staging), read back the VRAM experts of the layers the prefill borrowed, hottest first, before the next decode. Without it, exclusive tiers leave those experts on disk and the reply refills them through misses. |
| `FTI_LEND_RESTORE_MS` | ms | 3000 | The restore's time budget. |
| `FTI_LEND_RESTORE_BATCH` | 1-64 | 32 | Experts per batched read in the restore. |
| `FTI_PF_VRAM` | 1 | 1 | A streamed prefill takes the experts the VRAM tier holds from the tier (a device copy; ggml-sycl patch 30 converts the SOA layouts back) instead of reading them from disk and uploading them. Exact; device staging only. |
| `FTI_PROMOTE_D2D` | 1 | on | Exclusive tiers: a promotion's victim is copied device-to-device into a 16-entry staging ring on the compute queue (before the upload overwrites its slot) and read back to its RAM slot on a side queue (patches 33 + 35), landing one layer later; placement is identical to off. The settle falls from ~2.8 to ~1.7 ms per token; wall clock ~1.5% at best. |
| `FTI_WARM_COUNTS` | FILE | on | Warm start: the per-expert use counts are saved to FILE at shutdown and every ~65K fetches (atomic rename) and, at the next start, loaded; the engine then reads each layer's hottest experts (ranked by lifetime uses, which accumulate across runs; the decayed counts the cache evicts by are kept beside them) into the VRAM tier and the RAM tier before the first request (bounded by `FTI_WARM_START_S`, default 25 s; ~9 s). A missing or mismatched file is ignored. The launcher keeps one file per model under `~/.cache/ftinfer/`. First 500 tokens after a start: 16 -> 27 tok/s. |
| `FTI_TIER_CHECK` | 1 | | Diagnostic: every VRAM-resident expert read back and compared with the file (after the warm start and at shutdown). |
| `FTI_MTP_EXPERTS_VRAM` | 1 | with MTP | The draft head's experts on the device (else in host memory, computed on the CPU). |
| `FTI_MTP_DRAFT_VOCAB` | file | with MTP | Token ids the head may draft (a smaller LM head for the draft). |
| `FTI_NO_SPEC_L0` | 1 | with MTP | No layer-0 prefetch pass ahead of each step. |
| `FTI_MTP_SHARED_CELLS` | 1 | with MTP | The draft head attends over the cells the trunk's last attention layer selected for the same position (QSA), with that layer's mask, instead of densely over its whole cache. Drafts only; positions the last decode step did not cover stay dense. |
| `FTI_MTP_SHARED_CHAIN` | 1 / 0 | (1) | Chained drafts (`--mtp-drafts >= 2`) attend over the trunk's selected cells of the last committed position plus their own rows (host-built mask); 0 = dense. On by default with `FTI_MTP_SHARED_CELLS`. |

### Drafting and prompt lookup (server)

| Variable | Default | What it does |
|---|---|---|
| `FTI_DRAFT_COST` | 0.3 | Cost of one extra verify position relative to a one-token step, in the draft-length model (0.7 before the 3-4 position glue fused: a second draft never paid). |
| `FTI_MTP_MIN_P` | 0 (off) | Confidence gate: draft only while the head's own probability is at least this. |
| `FTI_MTP_MIN_P2` | 0 (off) | With `--mtp-drafts >= 2`: a 2nd/3rd draft only while the head's probability is at least this (the first draft keeps `FTI_MTP_MIN_P`). Not recommended: 2 drafts are slower than 1 on the B70 ([`RUNNING.md`](RUNNING.md)). |
| `FTI_MTP_ARGMAX_DRAFT` | off | At temperature > 0, draft the head's argmax instead of sampling it (A/B). |
| `FTI_LOOKUP_ENTER` | 12 | Prompt lookup: match length that switches a step into the lookup window. |
| `FTI_LOOKUP_PATIENCE` | 2 | Steps the lookup window may not pay before switching back. |
| `FTI_LOOKUP_MARGIN` | 0.15 | How much faster (tokens/ms) the lookup window must be to switch in. |
| `FTI_LOOKUP_FORCE` | off | Always take lookup steps (measurement). |
| `FTI_LOOKUP_DEBUG` | off | Log the lookup policy after each request. |

### Time sharing (server, `--timeshare`)

| Variable | What it does |
|---|---|
| `FTI_TS_ROUNDTRIP=S` | Test switch: every S seconds, at a yield point, checkpoint and restore the request's own sequence (the path a park takes), with nothing else running. On a fresh server the reply must not change: an exactness test of park/resume. |

### Expert cache, IO and memory (A/B and tuning)

| Variable | What it does |
|---|---|
| `FTI_SYNC_PROMOTE` | Expert promotions to VRAM complete synchronously (default: asynchronous). |
| `FTI_VRAM_LRU` | VRAM tier replacement by pure recency (default: frequency with staleness). |
| `FTI_LATE_NARROW` | The late fold of experts promoted mid-step sized to the promotion budget (`promote_per_layer` rows per position) instead of the full width (on in the launcher). |
| `FTI_PREFETCH_EARLY` | Submit the next layer's speculative reads before this layer's demand reads land (default: after). |
| `FTI_PREDICT_SHARED` / `FTI_PREDICT_PLAIN` | Predict routing from the residual with the shared expert / the bare residual (A/B). |
| `FTI_READ_SPLIT=k` | Issue every expert read as k pieces (1-8). |
| `FTI_DIO_512` | 512-byte direct-IO alignment instead of the page. |
| `FTI_SEPARATE_STAGING` | Prefill staging in its own VRAM instead of lent from the expert tier. |
| `FTI_SWEEP_FILE_ONLY` | The prefill sweep reads every expert from the file, not from the RAM tier. |
| `FTI_PAGEABLE_ARENA` / `FTI_PREFILL_PAGEABLE` | RAM tier / prefill staging in pageable instead of pinned memory. |
| `FTI_DIRECT_IO=1` | Expert, prefill and per-layer-embedding reads with O_DIRECT, bypassing the page cache (the default until 2026-11-30). Buffered is the default: RAM the tiers do not hold then caches the experts outside them; with O_DIRECT every miss, and every prompt batch's misses (which the tiers never admit), went to the NVMe again. |
| `FTI_SPLIT_MOE=0` | The decode layer's VRAM-resident routed experts back inside the layer graph. By default (since 2026-12-01) they run in a second graph queued behind it: the layer graph ends by copying the routing pack to pinned memory behind an event, and the host waits for that event only, so the layer's expert fetch, CPU experts and promotion uploads run while the GPU computes the VRAM experts (bit-identical: replay logits hash unchanged). Swift IQ3_XXS model: decode 32.9 -> 30.5 ms/token with the predictor off (speculation-off benchmark), a repeated 512-token request 36.2 -> 40.1 tok/s. |
| `FTI_PLE_WILLNEED=0` | Long prompts: no page hints for the PLE rows before the host gathers them. By default every page of the prompt's PLE rows (16 a token, scattered over the 28.8 GB table) is hinted with `POSIX_FADV_WILLNEED` from 8 threads first, so the kernel reads them at the device's queue depth instead of one synchronous fault per row: a 12,288-token prompt's PLE gather 5.0-6.5 -> 1.35 s, prefill 29-31 -> 26-27 s. |
| `FTI_CBATCH_KV=N` | Override the cache-batched prompt path's tokens x context cap (0 disables the rule). |
| `FTI_NO_CACHE_BATCH` | Short prompts as repeated decodes instead of one cache-batched step. |
| `FTI_GRAPH_STASH` / `FTI_GRAPH_STASH_MB=N` | Keep the decode layer graphs of other step widths (MTP verify steps) instead of rebuilding them (on in the launcher) / their budget (default 256 MB; graphs in a shared arena count nothing). |
| `FTI_GRAPH_ARENA=0` | The cached decode layer graphs each keep their own compute buffer (48 x 6-9 MB per step width) instead of sharing one per width (default: shared; bit-identical). |
| `FTI_CB_CPU_SHARE=0` | Prompts of up to 512 tokens: every expert on the GPU. By default the RAM-resident experts few of the batch's tokens route to are computed on the CPU beside the GPU (their bytes never cross the host link): benchmark prefill -10%, short prompts' time to first token -30-45%. Not bit-identical run to run. |
| `FTI_CB_CPU_ADAPT=0` / `FTI_CB_CPU_US1=us` / `FTI_CB_GPU_US=us` | The CPU share's split from fixed costs (CPU per routed pair, default 90 us; GPU per expert, 280 us) instead of running means of the measured ones: the same prompt splits, and answers, the same way every run. |
| `FTI_CB_NO_PIPE=1` | The batched prompt path fetches each chunk of experts after the previous one computed (the next chunk's reads otherwise overlap this chunk's upload and compute). |
| `FTI_CB_AHEAD=0` | Prompts from 64 tokens on the batched path: each layer's experts are fetched only after its routing. By default the layer graph also predicts the next layer's experts (its router on this layer's residual, top 12 per token), and right after this layer's routing the predicted ones that neither tier holds are read on the prefill reader thread into the second host staging, so the disk streams through this layer's MoE and the next dense graph. 400-token prompt: 75% of the predicted experts used, 85% of the misses covered; benchmark prefill 180 -> 161 s, 500-600-token prompts -0.7 to -1.1 s, agent first turns -3.4 s. Not bit-identical to `=0` (chunk order). |
| `FTI_HC_SPLIT=1` | Prompts run each hyper-connection mixer's down and inject projections as two matmuls over the normalized residual. By default they are one (the two weights are loaded as views of one tensor, no extra memory), so the 10240 x T residual is converted to BF16 once instead of twice: 12K prefill dense graphs -1.6%. Decode and verify steps (16 rows or fewer) keep two. |
| `FTI_CB_AHEAD_K=N` | Experts predicted per token for `FTI_CB_AHEAD` (default 12, at most 16). |
| `FTI_CB_AHEAD_MIN_T=N` | Smallest batch that predicts and reads ahead (default 64). |
| `FTI_CB_AHEAD_TRACE=1` | One stderr line per layer: experts read ahead, read time, how long before the wait it landed, the wait. |

### Decode and prefill graph (A/B against older paths)

| Variable | What it restores |
|---|---|
| `FTI_LEGACY_MOE` | The per-expert MoE path (instead of `mul_mat_id`). |
| `FTI_MOE_SEPARATE` | VRAM experts as a separate graph instead of inside each layer's graph. |
| `FTI_LEGACY_PREFILL` | The per-ubatch expert sweep instead of layer-major passes. |
| `FTI_LEGACY_PREFILL_MOE` | The grouped prefill MoE instead of `mul_mat_id` on the device. |
| `FTI_LEGACY_QSA_DECODE` | The older one-token sparse attention graph. |
| `FTI_LEGACY_UPLOAD` | Prefill expert uploads on the default stream. |
| `FTI_PACK_MULTI` | The readback pack for up to 4 positions (MTP verify steps) too; default one-token steps only (on in the launcher). |
| `FTI_HC_PRE_OP` | The hyper-connection mixer's sigmoid gate and stream mean as ggml's `DSV4_HC_PRE` (llama.cpp's own op, one kernel at every step width) instead of sigmoid, multiply and the mean (on in the launcher; replaces ggml-sycl patch 14's mean fusion). |
| `FTI_LIGHTNING_IDX=1\|2` | The sparse-attention indexer's block scores (relu per head, summed, plus the block bias) as ggml's `LIGHTNING_INDEXER` instead of a matmul and a head sum: no [blocks, heads, T] score tensor; the bias goes in as an F16 mask (+-1e9 become +-inf, the selection is unchanged) 1: decode and verify steps (on in the launcher: -21 us per attention layer graph, fewer launches); 2: prompt chunks too (slower there, +4-5 s on a 38K prompt, so prompts keep patch 16's head sum). |
| `FTI_MMV_ADJACENT` | A 2-4-position step's (the MTP verify) q8_0 projections of one input -- the DeltaNet's qkv and gate, the attention's q, k and v -- added to the graph next to each other, so `GGML_SYCL_FUSE_MULTI_MMV` can run each group as one launch. The same ops in another order (on in the launcher). |
| `FTI_LEND_FIT` / `FTI_LEND_FIT_MARGIN_MB=N` | A streamed prompt pass lends the expert tier only what it needs: the work set sized to the pass's tokens and the lent VRAM taken per layer (the last layers first) until it covers the staging, the arenas and N MB (default 256); the other layers keep their VRAM experts through the prompt. |
| `FTI_VISION_LEND_MB=N` | Server, `--vision-gpu`: an image encode first borrows N MB (default 3072; 0 = off) from the expert tier (the tower's weights are staged onto the device per image, ~0.9 GB, plus its activations) (per layer with `FTI_LEND_FIT`), as the image prompt's prefill does anyway: after a long conversation the decode graphs hold the free VRAM. |
| `FTI_LEND_LOG` | One line per streamed pass: device free memory at its end (as the SYCL runtime reports it, which can overstate it: 2 GB+ reported with 0.68 GB free per the driver), VRAM lent, and the work set / MoE / shared arena sizes. |
| `FTI_NO_FUSE` | No graph-level GPU fusions. |
| `FTI_NO_INPLACE` | No in-place writes of layer outputs. |
| `FTI_NO_PACK` | No packed readback of routing results. |
| `FTI_UPLOAD_SKIP` | Skip uploading zero partials when the device already holds zeros (on in the launcher). |
| `FTI_NO_INJECT_FOLD` / `FTI_DOWN_FOLD` | Do not fold the hyper-connection inject scale into the weights at load (upstream's fold) / fold the down scales too (ours, on in the launcher). |
| `FTI_FORCE_BATCHED` | Run one-token steps through the batched path (unit test of its permutation). |

### Diagnostics

| Variable | What it does |
|---|---|
| `FTI_CHECK_MOE` | Run the `mul_mat_id` MoE and the per-expert path on the same inputs and report differing values. |
| `FTI_CHECK_STRIDE` | Verify the expert-slice stride assumption of the prefill reader. |
| `FTI_VERIFY_UPLOAD` | Byte-compare every uploaded prefill expert slice with the file. |
| `FTI_SWAP_CHECK` | Compare every exclusive-tier read-back with the file. |
| `FTI_NAN_CHECK` | Report where a non-finite value first appears in decode. |
| `FTI_COLD_DEBUG` | Cold-tier offsets and which expert makes a partial non-finite. |
| `FTI_REVERSE_GROUPS` | Reverse the prefill expert-group order (isolates an order-dependent bug). |
| `FTI_TRACE_PREFILL` | Per-layer statistics of the prefill activations. |
| `FTI_ROUTE_DUMP=dir` (`FTI_ROUTE_STRIDE=k`) / `FTI_ROUTE_DUMP_DECODE=dir` | Dump prefill routing (every k-th token) / decode routing. |
| `FTI_GRAPH_STATS=1\|2` | Op histogram of the first layer graphs (2: the op sequence). |
| `FTI_REQ_PROFILE=1` | Server: after each request a `[fti-prof]` line with where its engine time went (prefill phases; decode layer graphs, CPU experts, I/O wait, promotions, host work), its expert lookups and hit rates, and the bytes read from disk by site (decode fetch, synchronous, prompt batch, prefetch). Deltas since the previous request: exact for requests that run one after another. |
| `FTI_PF_PROFILE=layer` | Per-node timing of one layer's first prefill chunk graph. |
| `FTI_PROFILE_MIN_US=N` | Smallest node delta the profilers print (default 8 us). |
| `FTI_VRAM_AUDIT` | Every device buffer the engine holds after init. |
| `FTI_HASH_PREFILL=1\|2\|3` (`FTI_HASH_LAYER=L`) | Run-to-run determinism: 1 hashes each prefill layer's intermediates and the logits; 2 hashes every node of layer 0's first chunk and reruns it in-process, then exits; 3 hashes every node of every chunk of layer L, then exits (compare two processes). |

### Test tools only

| Variable | Tool | What it does |
|---|---|---|
| `FTI_PPL_VERBOSE` | fti-gen | Print each replayed token's NLL. |
| `FTI_HASH_DECODE` | fti-gen | With `--replay-file --ppl`: an FNV-1a hash of every scored position's logits, in order. Two runs agree exactly when every logit of every position does: how a kernel change that claims to be exact is checked (freeze the VRAM tier with `--promote 0`, or keep promotions on: replays are deterministic). |
| `FTI_LOGITS_SAVE=FILE`, `FTI_LOGITS_CMP=FILE` | fti-gen | Write every scored position's logits to FILE, or compare a run with a saved one: positions identical, top-1 agreement, KL(saved \|\| this), the scored token's log-probability change, the largest logit change. For changes that are not bit-identical (how far they drift). About 1 MB per position. |
| `FTI_SEGMENTS=N` | fti-gen | Rates and tier shares per N decoded tokens. |
| `FTI_PROFILE_LAYERS=list\|all` | fti-gen | Per-node timing of those layers' cached decode graphs. |
| `FTI_IO_PROFILE` | fti-gen | Where decode waits for reads, per layer. |
| `FTI_MTP_NOVERIFY` | fti-gen | Load the head but decode without it. |
| `FTI_MTP_DRAFT2_TEST` | fti-gen | Score a second draft after each draft. |
| `FTI_RB_AT=k`, `FTI_RB_WRONG=d` | fti-gen | `--rollback-test`: which draft is wrong, and by how much its id is shifted. |
| `FTI_CKPT_BREAK=ov\|state` | fti-gen | `--ckpt-test` negative controls (the check must fail). |
| `FTI_DUMP`, `FTI_PROBE_LAYER` | fti-logits | Dump intermediate tensors (llama.cpp names) / which layer. |
| `FTI_LOOKUP_*`, `FTI_SIM_HEAD_P` | fti-lookup-test | Policy parameters; simulated head acceptance (default 0.80). |
| `FTI_VISION_FA=0\|1`, `FTI_VISION_WTYPE=f16\|bf16\|q8_0` | vision | Projector attention and weight type (experiments). |

## 5. Patched ggml-sycl switches (`GGML_SYCL_*`, `patches/ggml-sycl/`)

Off unless set; details per patch in [B70-SYCL.md](B70-SYCL.md).

| Variable | Patch | B70 | What it does |
|---|---|---|---|
| `GGML_SYCL_OUTPROD_NATIVE_MAX_K=K` | 03 | | Small OUT_PROD as a native kernel up to K (0 keeps GEMM for every shape). |
| `GGML_SYCL_FUSE_HC=1` | 04, 11 | 1 | Hyper-connection combine + norm fused (prefill). 2 also logs declines; 3 forces two passes (test). |
| `GGML_SYCL_FUSE_HC_DECODE=1` | 06 | 1 | The same fusion at decode sizes. |
| `GGML_SYCL_FUSE_HC_GATE=1` | 11 | 1 | The combine gate evaluated inside the fused kernel. |
| `GGML_SYCL_MMID_SMALL_T=1` | 01 | on | A MUL_MAT_ID of up to 8 tokens (a verify step) runs the fused one-token kernel per token, ids staying on the device. |
| `GGML_SYCL_TOPK_DIV_OUT=1` | 12 | on | The fused router top-k writes its normalised weights into the DIV's memory, so the fusion also fires at decode. Measured null (a launch traded for a wait). |
| `GGML_SYCL_MMVW=1` | 05, 22 | 1 | Wide-load bf16/f16 matvec for 1-4 tokens. |
| `GGML_SYCL_SMALLK=1` | 05, 22 | 1 | Small-K f32 matmul without oneMKL's per-call cost. |
| `GGML_SYCL_MOE_Q2W=1` | 07, 08, 22 | 1 | q2_0 MoE matvec, a 64-weight block per lane; with it the fused gate+up+SwiGLU. |
| `GGML_SYCL_FUSE_SPARSE_DECODE=1` | 10 | 1 | One-token sparse attention straight from the q8_0 cache. |
| `GGML_SYCL_TOPK_WG=1` | 13 | 1 | Work-group-wide top-k for the router and the predictor. |
| `GGML_SYCL_FUSE_HC_MIX=1` | 14 | 1 | The hyper-connection mixer's SiLU as the bf16/f16 one-token matvec's epilogue. |
| `GGML_SYCL_FUSE_ADDCHAIN=1` | 15 | 1 | Chains of 2-4 ADDs as one kernel. |
| `GGML_SYCL_FUSE_MOESUM=1` | 15 | 1 | MoE weighted sum reading the expert rows in place. |
| `GGML_SYCL_FUSE_CONV=1` | 15 | 1 | One-token DeltaNet conv as one kernel. |
| `GGML_SYCL_FUSE_IDX=1` | 16 | 1 | Prefill indexer per-head score sum as one kernel (bit-identical). |
| `GGML_SYCL_IQ4_SOA_LPR=16\|8\|4` | 17 | 8 | Force the IQ4_NL_SOA matvec's lanes per row. 8 on this model's 20-block expert-down rows: -17% against the default 16. |
| `GGML_SYCL_Q8W=1` | 18 | 1 | The wide Q8_0 matvec kernel (a whole block per lane, 16-byte loads); one-token Q8_0 matmuls take it only where llama.cpp's dispatcher picks MMVQ (on the B70 it picks its exact ESIMD kernel). Needed by `GGML_SYCL_Q8W_NCOLS`. |
| `GGML_SYCL_DMMV_NCOLS=1` | 24 | 1 | 2-4-column Q5_K/Q6_K matvecs through the ESIMD kernel (the MTP verify step). |
| `GGML_SYCL_FUSE_SPARSE_PREFILL=1` | 25 | 1 | Long prompts: QSA attention gathered per query on DPAS (also changes the engine's graph order; =2 is the order only). |
| `GGML_SYCL_SPF_MIN_KV=N` | 25 | 45056 | Below n_kv N the dense path runs. |
| `GGML_SYCL_SPF_MIN_T=N` | 25 | (256) | Chunks of fewer queries (decode, verify steps, short turns) take the dense / decode path. |
| `GGML_SYCL_SPF_CHECK=1` / `GGML_SYCL_SPF_DEBUG=1` | 25 | | Run dense and gathered and compare per layer / report where the matcher stops. |
| `GGML_SYCL_DNNL_DETERMINISTIC=1` | 26 | 1 | oneDNN matmuls in deterministic mode (no split-K atomic accumulation): the same bits every run. |
| `GGML_SYCL_TOPK_DETERMINISTIC=1` | 27 | 1 | Radix top-k emits in column order, ties to the lowest index, no atomics (the QSA indexer's block selection reproducible). With 26: bit-identical runs. |
| `GGML_SYCL_Q8W_NCOLS=1` | 28 | 1 | 2-4-column Q8_0 matvecs (the MTP verify step) through patch 18's wide kernel, each weight block loaded once for all columns; needs `GGML_SYCL_Q8W`. A column's result equals the one-column kernel's. |
| (no switch) | 30 | | CPY from Q2_0_SOA / IQ4_NL_SOA to the canonical blocks (used by `FTI_PF_VRAM`). Patch 29 was tried and is not in the series. |
| (no switch) | 31 | | Q8_0_SOA: the type, its conversions, dequantize and CPY, and the one-token MoE matvec (8 lanes per row for the 20-block expert-down rows: the widest with no idle lane). |
| `GGML_SYCL_Q2_LPR=16\|8\|4` | 32 | 8 | Lanes per row of the one-token q2_0 MoE kernels (gate/up + SwiGLU fused, and the wide matvec); 8 on 40-block rows: -9% against 16. |
| (no switch) | 33 | | `ggml_backend_sycl_init_side_queue`: a backend on its own in-order queue of the device (the side queue `FTI_PROMOTE_D2D` reads back on). |
| (no switch) | 35 | | `ggml_backend_sycl_copy_d2d_async`: a device-to-device copy queued on a backend's stream (for `FTI_PROMOTE_D2D`). |
| `GGML_SYCL_FUSE_SCALE_SILU=1` | 37 | 1 | A SCALE and the SILU that reads it (the hyper-connection mixers) as one kernel. |
| `GGML_SYCL_FUSE_GATE_BCAST=1` | 37 | 1 | A sigmoid/silu/softplus of a [1, rows] gate and the MUL that broadcasts it (the shared expert's gate) as one kernel. |
| `GGML_SYCL_FUSE_ROUTE_GATHER=1` | 37 | 1 | The in-graph MoE's lookups: the routed ids' CONT with the slot-table gather, and the mask gather with the gate-weight MUL, as one kernel each. |
| `GGML_SYCL_FUSE_PREDICT=1` | 37 | 1 | With `GGML_SYCL_TOPK_WG`: the next-layer predictor's top-k with the CPY, CONT and GET_ROWS of its first k, as one kernel. |
| `GGML_SYCL_FUSE_ADDCHAIN_VIEWS=1` | 37 | 1 | With `GGML_SYCL_FUSE_ADDCHAIN`: the ADD chain also when view nodes sit between its ADDs. |
| `GGML_SYCL_FUSE_CONV_T=1\|2` | 38 | 1 | The DeltaNet conv of a 2-4-position step (the MTP verify): concat with the state, the new state and rollback copies, conv and SiLU. 1 = one kernel, the sum written as the stock kernel's 4-tap unrolled loop (bit-identical); 2 = the concat and its copies only, the stock conv + SiLU kernel after it (exact by construction, one launch more: the fallback if a compiler update changes mode 1's rounding). |
| `GGML_SYCL_FUSE_POOL=1` | 38 | 1 | The sparse-attention indexer's mean pool (the CONTs of its strided slices, their ADDs and the SCALE) as one kernel. |
| `GGML_SYCL_FUSE_MASK=1` | 38 | 1 | The cell mask (SUB of n_past, SCALE, STEP, SCALE, CPY to f16) as one kernel, one work-group: every read before any write, since its output may reuse the cell positions' memory. Up to 16,384 cells x positions. |
| `GGML_SYCL_FUSE_MULTI_MMV=1` | 39 | 1 | Two or three Q8_0 matvecs of 2-4 columns that read the same input and run one after the other (the engine's `FTI_MMV_ADJACENT` puts them there) as one launch of patch 28's kernel: the input quantized once, each row computed as the separate launch computes it (bit-identical). |
| `GGML_SYCL_MMID_SOA_T=1` | 40 | 1 | With `GGML_SYCL_MMID_SMALL_T`: a MUL_MAT_ID of 2-4 tokens over Q8_0_SOA / IQ4_NL_SOA experts (the MoE down projections, the late fold) as one quantization of every token's rows and one launch, instead of both per token. Each row computed as the one-token kernel computes it (bit-identical). |
| `GGML_SYCL_MOE_IQ_GLU=1` | 43 | 1 | An i-quant expert layer's MUL_MAT_ID(gate) + MUL_MAT_ID(up) + GLU(swiglu) at 1-4 tokens (IQ2_XXS/XS/S, IQ3_XXS/S experts) as one quantization and one kernel, each product with the unfused one-token kernel's lane mapping and reduction (bit-identical at one token, decode logits hash checked; at 2-4 tokens, where the unfused MUL_MAT_ID takes another kernel, each token's products are a one-token step's). Swift IQ3_XXS model: decode layer graphs recurrent 459 -> 434 us, attention 617 -> 591 us. |
| (no switch) | 44 | always | A skipped slot (expert id -1) in the fork's own MoE kernels (Q2_0 wide, IQ4_NL / Q8_0 SOA at 1 and 2-4 tokens, Q2_0 gate + up + GLU wide): the row is written 0 and the work-group returns, as upstream's kernel does. The engine's late fold marks its empty rows -1 (it ran over slot 0 at weight 0 in every layer graph): decode layer graphs 24.6 -> 23.4 ms/token on the speculation-off benchmark, logits hash unchanged. |
| `GGML_SYCL_MMID_SCHED=3` | upstream (+46) | 3 | Long prompts: the device-scheduled grouped dequant-GEMM for MUL_MAT_ID also when the experts' slices are wide (upstream takes it only up to 64 rows an expert on average, else a per-expert GEMM loop with a host sort). Swift IQ3_XXS, a 6,144-token chunk (~120 rows an expert): IQ2 gate 23 -> 13 ms, IQ3_S gate 23 -> 9.6, IQ4_NL down 24 -> 5.6; benchmark prefill MoE 42.1 -> 35.2 s, the 48K prompt 81.9 -> 78.9 s. |
| (no switch) | 46 | always | The fork's Q2_0 in the fused dequant-GEMM (grouped and plain): an A stage decoding half a 64-value block, its traits, the format visitor, the type gate (K % 64) and `GGML_SYCL_XMX_GATHER_TYPES` bit 15. A prompt's Q2_0 down projections leave the per-expert loop: 16.0 -> 13.5 ms a 6,144-token chunk (the joint_matrix kernel; the ESIMD one does not take Q2_0 yet). GPU vs CPU NMSE 2.9e-5, as IQ4_NL. |
| (no switch) | 47 | always (with `GGML_SYCL_MMID_ESIMD`) | The fork's Q2_0 in the ESIMD grouped dequant-GEMM (the kernel IQ4_NL and the IQ3 types take): a 6,144-token chunk's Q2_0 down projection 13.5 -> 5.0 ms (40 TFLOP/s); the whole MoE of an IQ2_XS / Q2_0 layer 74 -> 37 ms with `GGML_SYCL_MMID_SCHED=3` and patch 46. GPU vs CPU NMSE unchanged (2.9e-5). |
| `GGML_SYCL_FUSE_MULTI_MMV_GLU=1` | 40 | 1 | With `GGML_SYCL_FUSE_MULTI_MMV`: when the two merged matvecs are a SWIGLU's gate and up (the shared expert) and only it reads them, the same launch writes silu(gate) * up; the two products never reach memory (bit-identical). |
| `GGML_SYCL_LIDX_DECODE=1` | 40 | 1 | The sparse-attention indexer (LIGHTNING_INDEXER) at 1-4 queries with f16 keys: one sub-group per key row for every query (the row read once instead of once per query), 32-bit indexing; each score computed as the stock kernel computes it (bit-identical). 15,000 blocks x 2 queries: 63 -> 43 us. |
| `GGML_SYCL_TOPK_SCAN=1` | 40 | 1 | With `GGML_SYCL_TOPK_DETERMINISTIC`: the radix top-k emits in contiguous column chunks per sub-group with one work-group exchange per row (four work-group collectives per 1,024 columns before); the same indices in the same order. k 513 of 15,000 x 2 rows: 54 -> 22 us. |
| `GGML_SYCL_FUSE_MOESUM_W=1` | 40 | 1 | With `GGML_SYCL_FUSE_MOESUM`: the late fold's gate weights (a strided view the graph gathers with a CONT) read in place by the MoE sum; the CONT launches nothing. |
| `GGML_SYCL_FUSE_PACK_IDS=1` | 40 | 1 | With `GGML_SYCL_FUSE_ROUTE_GATHER`: the routed ids' f32 copy into the readback pack written by the route-gather kernel instead of a later CPY, when nothing between reads or writes the pack or the ids. |

## 6. Upstream ggml and runtime variables the launcher sets

| Variable | B70 | What it does |
|---|---|---|
| `GGML_SYCL_FA_ONEDNN=1`, `GGML_SYCL_ENABLE_MKL_FA=0` | set | Flash attention through oneDNN (not oneMKL). |
| `ONEAPI_DEVICE_SELECTOR=level_zero:0` | set | Use the first Level Zero GPU only. |
| `UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1` | set | Allow device allocations above the default per-allocation limit. |
| `SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=1` | set | Immediate command lists (lower launch latency). |
| `KMP_BLOCKTIME=1` | set (a caller's value wins) | OpenMP threads spin 1 ms after a parallel region before sleeping. With 0 every CPU expert call woke the pool: a lone CPU expert cost 345 us, with 1 ms 220 us (decode CPU experts 1.9 -> 1.0 ms per token on a benchmark); 10 ms slowed the layer graphs 11% (spinning next to the GPU work), 2 ms gained nothing over 1. |
| `NEOReadDebugKeys=1 EnableSharedSystemUsmSupport=0` | launcher | Shared-system USM off in the compute runtime (measured at no cost). |
