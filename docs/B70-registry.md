# B70 experiment registry

What has been tried for speed and quality on the Arc Pro B70, what it measured, and what is left to try. The point
is to avoid re-running dead ends: **before retrying a rejected item, check its "revisit when" column.** The patch
series is described in [`B70-SYCL.md`](B70-SYCL.md), the run configuration in the README.

Measurement notes that apply throughout:

- **Decode varies between server starts** by up to ~13% on the reference machine: how fast missed experts come off
  the NVMe differs from start to start. Compare configurations with interleaved arms (A-B-A-B), three or more
  starts each.
- **A change that alters rounding also alters routing.** Greedy decode drifts onto other tokens and other experts, so
  per-token counters stop being comparable. For kernel changes, time a teacher-forced replay
  (`fti-gen --replay-file`), which reports the decode split over identical tokens.
- **Quality** is natural-text NLL (lower is better) over 1,024 tokens after an 8K prompt, measured both through
  prefill and token by token through the decode path (the reference for the sparse attention).

Last updated: 2026-10-20.

## Adopted

Everything adopted is in the README's **Major improvements** table (what, where, measured effect); each ggml
patch in detail in [`B70-SYCL.md`](B70-SYCL.md).

## Tried and rejected

| Experiment | Result | Revisit when |
|---|---|---|
| `--spec-block` | slower: the duplicate block costs more GPU time than its prediction saves in I/O | graph time drops far enough that prediction dominates |
| `--mtp` draft head | 15-25% slower: 79-92% acceptance, but a draft + verify step costs 2.1-2.4x a plain step | the verify step gets one-token kernels and GPU experts |
| `--batch 32768` | the prefill borrows too much of the expert tier: decode right after drops sharply | — |
| `--batch 8192` / `4096` | prefill -19% / -24%; each halving doubles the passes over the expert set | only if VRAM is needed elsewhere |
| `--batch 24576` | +3-5% prefill with v2, decode unaffected; not adopted yet | re-measure decode after a long prefill with v3 (51% VRAM coverage) |
| Power cap below 140 W | 140 W -6%, 130 W -13-15% | — |
| Power cap 120 W (vs 140 / 160 W), overlay v4 with the draft head | 140 W +6-7%, 160 W +11-13% over 120 W, prefill and decode alike (short decode 30.5 / 32.6 / 33.8 tok/s; 100K prefill 443 / 471 / 499); card power in decode 120 / 139 / 156 W | 120 W kept for acoustics (coil whine at higher caps) |
| `--vram` above 25 (overlay v4) | 25 leaves ~0.7 GB free at a full context with an image and nothing evicted; 26 was below that already with v2 (1.8 GB free after init, under the engine's reserve check) | a card with more VRAM |
| Rank-counting argsort (one barrier instead of bitonic stages) | +4% decode graph time | a top-k that reads each value once |
| A larger locked RAM expert tier (`--ram 11` / `13` vs 8, preferred config) | 15% fewer expert misses but decode unchanged within the between-start I/O spread; 40K prefill 3.7% slower at 11, 7% at 13 | once expert-read speed is stable between starts |
| Q8_0 matvec with 2 or 4 rows per sub-group (activation loads shared across rows) | no faster than one row (21.6 / 21.6 / 22.6 us per call): the activation re-reads hit the cache | — |
| Hyper-connection mixers at Q8_0 without patch 21 | quality unchanged, GPU time -1.8 ms/token, but host launch time +1.8 ms/token (activation quantize, unfused SiLU, the scale not foldable exactly) | adopted with patch 21 (overlay v4) |
| Split-K Q8_0 matvec for matrices with few rows | no faster than one sub-group per row | — |
| One-token Q8_0 matvec on f32 activations (no quantize kernel; SiLU/scale epilogue) | launch time -33 us per layer graph, but GPU time +42 us (f32 converts and FMAs cost more than dp4a): +0.4 ms/token on the preferred config | produce q8_1 activations in the producing op instead |
| q8_1 reuse alone (patch 19 without 20) | 108 fewer quantize launches per token but only ~-0.1 ms/token: the quantize kernel is cheap, the generic matmul routine around it is not (hence patch 20) | — |
| Top-k with a row in one sub-group (values in registers, no work-group barriers; patch 13 pays one per selected value) | 2x slower at decode shapes (predictor 8.0 -> 16.9 us, router 6.9 -> 12.2 us); correct | never in this form: patch 13's top-k is 0.70 ms/token in total |
| Grouped oneMKL `gemm_batch` for the prefill MoE | no faster than per-expert GEMMs; prefill unchanged | — |
| Grouped XMX MUL_MAT_ID kernel (joint_matrix, one launch over all experts) | correct, +3% prefill at 40K; the kernel plateaus near 20 TFLOP/s | the kernel gets well past that |
| Device-side routing for the prefill MoE | same +3%: the host round trips were not the bottleneck | — |
| Tile-sparse prefill attention (skip K/V tiles the selection does not use) | not viable: tiles a kernel can run efficiently still touch 44-92% of the dense work | — |
| Async prefill expert uploads on a side queue | correct, no gain: the graph's small host-to-device copies wait behind queued upload pieces | a queue/engine setup where copies really run concurrently |
| Pinned vs pageable prefill staging; keeping the device staging between requests | no effect | — |
| Deeper expert prefetch pool | no effect: the demand wait comes from misses, not queue depth | — |
| IQ4_NL kernels: one block per lane (8-32 lanes/row), rows staged in local memory, table in registers, aligned layout alone | all ~110 GB/s: the stock table lookup is ALU-bound (`dpct::byte_level_permute` is written with 64-bit variable shifts) | superseded by patch 17's local-memory table |
| Q4_K expert gate/up | 2.3x faster kernel, but bigger blocks cut VRAM residency: net decode worse | the expert tier can hold the whole model |
| F16 / Q8_0 experts; MXFP4, Q5_0, Q3_K | slow or too big here | MXFP4: see ideas (its lookup is the same emulated permute) |
| Level Zero knobs (counter-based events, single-thread mode, in-order lists) | no change: layer-graph time is device-side | — |

## Where decode time goes (preferred config, 2026-09-26)

Short-prompt warm decode on the reference machine, ~40 ms/token (~25 tok/s), from the server's `/stats` decode
split (`tools/perf/decab.py`):

| part | ms/token | what it is |
|---|---:|---|
| layer graphs on the GPU | ~26 | dense matvecs (Q8_0 in overlay v3: ~7.4; ~6.4 with patch 18; patches 19-20 then cut their host-side launch cost), bf16 hyper-connection matvecs (~5.5, at bandwidth), GPU experts (IQ4_NL down ~1.5, Q2_0 gate/up ~1.3), attention, DeltaNet, ~5,000 small kernels |
| expert I/O | ~7.6 (7-13 between starts) | waiting for missed experts read from the NVMe (~4 misses/token; 51% of expert blocks fit in VRAM) |
| host | ~6.5 | CPU-computed experts (~7/token), routing readback, promotions |

## MTP, the Strata recipe (2026-10)

Ideas from [Strata](https://github.com/Niko1221/Strata) (a CUDA/HIP engine for this model) ported to this engine,
measured on overlay v2 (stock GSQ-RCO Q2_0 + Unsloth tensors), vision loaded, one draft per step.

| Change | Measured | Status |
|---|---|---|
| Head with Q2_0 experts (per-block least-squares scale), all on the device, 0.81 GB | ~35% relative RMS on the experts (the 2-bit optimum); ~80% acceptance | adopted |
| Confidence gate (p >= 0.5), up to 3 drafts | 2.4-2.8 tokens per step, but T changes every step: graphs rebuilt per step, or a per-T graph cache that needs more device memory than `--vram 24` leaves; one device-lost fault under it | rejected for now (revisit with VRAM headroom) |
| Head logits read back only when sampling; draft vocabulary; no layer-0 prefetch pass | host time per step ~9.5 -> ~4.4 ms; the prefetch pass's speculative reads also crowded the drive | adopted |
| Draft vocabulary: English/code (40,525 ids) vs + Latin-script tokens (74,557) | Spanish acceptance ~46% -> ~66% (78% with the full vocabulary) for +0.3 ms of head | the Latin-script one |
| AVX2 Q2_0 dot product (patch 23) | 2.6x per core; end to end the CPU expert time -12% (per-call overhead dominates) | adopted |
| Verify-step attention: cache-free work, then indexer/scoring/top-k/masks batched over the positions | 167 -> 126 kernels per attention graph at T=2, layer graphs 28.4 -> 27.4 ms per step, identical answers | adopted |
| Promotion budget kept at the one-token value for verify steps | no change | rejected |
| Prefix cache with the head (checkpoints carry its state) | restores in ~110 ms, drafting continues | adopted |
| Exclusive expert tiers (`FTI_RAM_EXCLUSIVE=1`), `--ram 8`, A/B in one window | expert I/O per step 14.4 / 12.3 / 11.6 -> 2.4 / 0.7 / 2.5 ms; essay / code / t=0.7 32.5 / 37.6 / 37.6 -> 44.9 / 46.8 / 44.1 tok/s; decode after a 20K prompt 19.1 -> 17.1 (64 tokens, one sample: the prefill-lent layers' VRAM experts go to disk); 40K prefill, prefix-cache restores, vision unchanged; every read-back byte-exact | adopted (opt-in switch) |
| Exclusive at `--ram 11`; and with the prefill-lent layers inclusive (`FTI_RAM_LENT_INCLUSIVE=1`) | 47.7 / 47.9 / 46.2 tok/s, after 20K 20.8, but the VMs swap (+1.5 GiB, ~260K pages in); lent-inclusive: 40.8 / 45.9 / 38.8, after 20K 22.1 (less coverage for short prompts) | 8 for now; zone split not worth it |
| The exclusive tier's per-layer settle (stream sync after the promotion copies) | all of it is the copies' transfer at PCIe Gen3 speed (~14 GB/s: ~8 promotions/step, up to ~35 MB/step both ways), no host work; a read-back off the critical path would save <= ~1 ms/step and needs a second device queue | not pursued |
| `FTI_SWAP_MIN_EF` (cold victims not read back) | fewer read-backs, more disk reads: slower at every threshold (2 / 4 / 8) | rejected (off) |
| Two or three head drafts every step | a step's layer graphs grow ~12 ms per extra position (1 / 1.37 / 1.73x) against +0.55 / +0.47 committed tokens: -6 / -10% on ordinary text, +8 / +12% on copying replies; three drafts run out of device memory at `--vram 24` | rejected: one draft |
| Prompt-lookup drafts, 2 per lookup step (`--lookup-drafts 2`) | exact; +1..+8% on copying replies (mean ~+4%), ordinary text unchanged, ~230 MiB of device memory. The policy needs a warm-up skip after a window-size change (the first steps run ~2x) and costs trusted only after several steady samples | built, off by default |
| Per-kernel cost of 1-4 positions (unitrace, plain / 1 / 2 / 3 drafts) | per extra position: q2_0 MoE +3.5-4.5 ms (each position's own experts), dense Q5_K/Q6_K +2.3 to the first extra (the one-column ESIMD kernel is left for the generic n-column MMVQ) then +1.5, attention +0.55, an element-wise broadcast +1.4 from 3 positions | targets below |
| 2-4-column Q5_K/Q6_K matvecs through the reordered ESIMD kernel (patch 24, `GGML_SYCL_DMMV_NCOLS=1`) | verify-step layer graphs 32.0 -> 29.9 ms; decode +5-7% (A/B/B/A); identical greedy answers; verify positions now use f32 activations as one-token decode does | adopted |
| q2_0 MoE GLU expert dedup across the verify step's positions (a shared expert's rows read once) | bit-identical by construction; no gain (layer graphs ~30.5 ms both ways) | rejected |
| Gathered sparse prefill attention, first versions (per-query gather; then DPAS with the GQA heads as matrix rows) | correct (max diff ~1e-3 relative per layer); slower than oneDNN's dense SDPA on XMX at 8K and 79K | superseded by the row below |
| Gathered sparse prefill attention (patch 25, `GGML_SYCL_FUSE_SPARSE_PREFILL=1`, `GGML_SYCL_SPF_MIN_KV=45056`): streaming cell compaction, Q held in registers, halfword q8_0 loads, dense below 45K cells or 256 queries | per-call ~0.22 -> ~0.14 s; prefill 100K 226.6 -> 213.3 s, 124.5K 295.1 -> 253.5 s, 79K equal; through the server +12% at ~100K and at 126K + image; at the VRAM limit nothing evicted. Without the 256-query floor, decode after a long prompt fell 12.8 -> 8.8 tok/s (one work-group per query and kv head) | adopted |
| Expert RAM tier size `--ram 11 / 12 / 13 / 14` (exclusive tiers) | short decode flat (~43-45 tok/s); at 14 the worst case (130K + image) swaps 7.0 vs 4.5 GiB, major faults 3.0 vs 1.5 M, its decode 8.4 vs 14.5 tok/s | 11 kept |
| **The configuration** (`--vram 24` + head vs `--vram 25` without) | ~+13% short-prompt decode; at the limit (image + 126K document) ~0.45 GB free, nothing evicted | adopted |

## Ideas -- not yet tried

Ranked by expected gain for the preferred config (overlay v4, patches 01-21, `--vram 25`) per effort. Decode is now
close to GPU-bound -- per layer graph ~310 us of host launch overlaps ~450 us of GPU work -- so GPU work, expert
misses and expert I/O are what is left; launch-side savings no longer pay. When one is tried, move it to a table
above. Effort: S = a kernel, a switch or one measurement session, M = a few days, L = a week or more.

| Idea | Expected | Effort | Helps the preferred config | First step |
|---|---|---|---|---|
| A fresh decode-time budget on the current build | the map for the GPU-side ideas below (the one above predates patches 18-21) | S | yes | per-kernel device time and effective GB/s per kernel family |
| Expert residency | the largest decode lever: ~2.2 misses/token cost expert I/O and most of the host time, more at long context | M-L | yes | misses per token at 20-100K; keep the most-used experts resident |
| Find the start-to-start expert-read variance | identical reads vary +-9% between starts; cleaner comparisons | S | yes | background discard (TRIM) and the drive's host-memory buffer are left; ruled out: filesystem compression, the I/O scheduler, drive temperature, CPU clock, page-cache state |
| Prefill upload overlap on a dedicated copy engine | ~8-15% prefill | M | yes | route uploads to a separate copy engine; keep the graph's small copies off that queue |
| Expert matvec kernels (IQ4_NL down, Q2_0 gate/up) closer to bandwidth | ~0.5-1 ms/token | M | yes | effective GB/s of each in the new budget |
| The remaining BF16 one-token matvecs | up to ~0.6 ms/token if the tensors can take Q8_0 | S-M | maybe | which tensors they are; the indexer projections are BF16 in Unsloth's quants too |
| Deterministic greedy decode | reproducibility; cheaper quality comparisons (NLL varies ~0.04 between identical runs) | M | hygiene | find the op whose result varies between runs |
| Prefill DeltaNet | a few % prefill | M | yes | per-kernel profile at 40K |
| XMX grouped MoE kernel past 20 TFLOP/s | a few seconds per 40K prefill | L | yes | tile and SLM layout profile |
| GSQ-RCO IQ3_S (3.50 bpw) as a base model | quality/speed vs v4 unknown | M | maybe | NLL through the decode path + decode speed vs v4 |
| One graph per token (instead of 48 per-layer graphs) | small now that decode is GPU-bound | L | small | only if the host is back on the critical path |
| Patch 17's local-memory table for MXFP4 / IQ4_XS | several-x faster kernels for those types; upstreamable | S-M | no (v4 uses neither) | port the lookup, bench against the CPU with a 64-matmul graph |
| Host RAM large enough for every expert not in VRAM (~22 GB on top of the system) *(Strata's design)* | takes the NVMe out of decode: est. +15-20% short-prompt decode, more at long context, and no read variance | hardware | yes | re-size `--ram` with an A-B-B-A after the upgrade |
| Startup expert profile *(Strata)* | warm first requests after a model switch | S-M | maybe | rank (layer, expert) pairs from a routing dump; pre-fill the VRAM tier at load |
| The CPU experts' per-call overhead | ~0.3 ms per CPU-computed expert of which the dot products are ~0.05-0.1 (thread wake-up, activation quantization, the CPU graph) | M | yes | per-call timing of the CPU MoE path; a persistent worker pool |
| ~~Gated-delta-net writing its rollback snapshot itself at T=2~~ **tried 2026-10-05: exact, no measurable gain (see below)** | ~1 ms per verify step (36 x 3 MB copies and their kernels) | M | MTP | the state and its snapshot in one allocation, so the existing fused cache write applies |
| Prefix cache on disk, kept across restarts *(Pennyroyal's HiCache/NIXL tier)* | a returning long conversation after a restart restores in ~1-2 s instead of a full prefill (~225 s at 100K); the RAM pool can shrink or spill parked sessions | M | when the process restarts mid-conversation | write each pool entry to NVMe in the background while idle; a namespace hash of everything that changes the bytes (weights, engine commit, ggml tree, KV type, context, head, draft vocabulary, determinism switches); byte-exact round trip through disk |
| BF16 recurrent (gated-delta-net) state, F32 compute *(Pennyroyal)* | ~1% decode (113 MB/token less traffic); rollback snapshots and the 118 MB fixed part of every checkpoint halve | M | small | the GDN kernel loading/storing BF16 state; decode-only NLL and a 100K needle check |
| ~~Promotion settle one step later~~ **tried 2026-10-20: exact, -0.2% (see Decode round 3 and `dropped-features.md`)** | the ~3 ms per step the per-layer promotion settle costs (a second queue alone did not overlap it): up to ~6% decode | M | yes | an event per layer after its promotions; settle layer L's at its next fetch instead of after its MoE |
| Promotion reorder off the GPU | the SOA reorder kernel per promoted part: ~1-1.5 ms per verify step | M | yes | keep RAM slots in the device layout, so a promotion is a plain copy |
| Staged Q8_0 experts through patch 31's kernel | ~0.3 ms per verify step (they still take the stock kernel) | S | yes | convert them to Q8_0_SOA in the staging upload |
| IQ4_NL expert down closer to bandwidth | ~1 ms per verify step (now ~290 GB/s) | S-M | yes | more rows per work-group to amortize the LUT build, or the LUT in registers |
| Layer-chain timeline (first step of the four below) | decides which of them is worth doing | S | yes | trace one decode layer: kernel durations, idle gaps between kernels, work-groups per kernel against the card's capacity; a layer costs ~0.45 ms of GPU time against a ~0.18 ms bandwidth floor and host launch is already hidden **Done 2026-10-14:** under the tracer decode runs ~5x slower, so the gaps are unusable; per token 3,402 kernels, 20.3 ms of kernel time (mean 6.0 us) in a ~33 ms step (device ~60% busy), 67% of kernels launch < 64 work-groups (the small elementwise ones; the matvecs launch 320-800 groups and fill the card), 397 q8_0 matvec launches take 7.4 ms, 579 quantize launches; a 2-token step costs 2.9x one token. Supports fusing the small kernels; a gap-accurate trace needs a lighter tracer. |
| Persistent-kernel bandwidth probe (follows the grid-barrier probe) | decides whether a megakernel can lose bandwidth | S | no | **Done 2026-10-14:** 1 GiB read in 64/16/4 MiB phases; one persistent launch with a bounded software grid barrier between phases reaches 585 / 570 / 502 GB/s at 32 groups x 1024 items (separate launches: 580 / 555 / 484); under 32 groups x 256 it cannot saturate (16 groups = 160, 32 = 275, 64 = 437 GB/s). Barrier ~0.9 us vs ~1.3 us per queued kernel boundary, so the win comes from widening small ops, not the barrier. |
| Warm start of the expert tiers | the first ~1000 tokens after every start decode at 49 ms vs ~32 warm (27 NVMe reads per token vs 7): ~17 s extra per start | M | yes | persist the per-expert counts at shutdown or take them from a profile run and preload the hot set before the first request; a seeded tier serves 91% of the first 100 tokens from VRAM vs 75% from empty, steady after ~200 tokens either way |
| Offload analysis (policy, prediction, swapping) | **Done 2026-10-14, mostly negative.** A simulator of the cache rule on recorded routing traces (validated against the engine's counters): LRU, full-scan LFU and the sampled rule are within 0.1% of each other; an oracle that knows the future saves ~1 NVMe miss per token; static or profile-seeded VRAM tiers serve 53-56% (cross-workload) or 92% (in-sample) against 97% for the dynamic tier; cheap predictors (history, cross-layer co-occurrence) catch at most 5-15% of the lookups that miss VRAM and ~0% of the NVMe misses; random expert-size reads saturate the drive at 3.2-3.3 GB/s from 3 reads in flight and splitting them is worse. Left: cheaper promotions (the settle and reorder items above; 12-16 promotions per token are inherent), the warm start, and VRAM capacity (~0.7 ms per token per GB) |
| Fuse more of the layer chain | fewer dependency barriers and kernel ramp-ups; earlier fusions paid 1-3% each | M | yes | chains of several ops from the timeline's gap list (norm, mixer, router, top-k), each exact against the unfused path **Step 1 done 2026-10-14 (patch 34, `GGML_SYCL_Q8_PROD`, opt-in, not in any config):** one-token UNARY+MUL / SWIGLU producers read next by a direct-path Q8_0 matvec also write the q8_1 copy into the reuse cache (about 96 of ~579 quantize launches per token gone). Bit-exact (replay NLL identical in 8 A-B-B-A arms, `Q8_PROD` backend tests 10/10, MUL_MAT q8_0 43/43) but no measurable speed gain (+0.5% +-1.5%): a removed launch is worth under ~2 us here. For a megakernel that puts the ceiling at ~10-20% before barrier cost. |
| Concurrent compute branches | the shared expert, routed experts and projections are independent but run back to back on one queue | M | yes | check what ggml-sycl already overlaps; then two in-order queues with events at the joins **Measured 2026-10-14, dropped:** the card exposes one compute queue and runs one kernel at a time. A two-queue and an out-of-order-with-events microbenchmark of the layer pattern (a big streaming read beside a chain of 3-12 tiny dependent kernels) shows no overlap even when the big kernel uses 32 of ~256 work-group slots (130.3 us serial vs 126.9 / 128.7 us), and each fork+join costs ~6 us. Raw Level Zero command lists without barriers are the only untested route. |
| Small expert kernels that fill the card *(generalizes the two kernel items above)* | expert matvecs run at 85-290 GB/s against ~470 for the best dense kernel; ~1 ms per step on IQ4_NL down alone | S-M | yes | more rows per work-group, split-K, the lookup table in registers via sub-group shuffles |
| Decode batched across sessions | aggregate throughput with several clients (not single-stream speed): the layer chain costs about the same per step for 1 or 3 sequences | L | yes, for concurrent clients | per-sequence state in one step; measure how fast the union of routed experts grows with the batch |
| Grid-wide software barrier (per-layer persistent kernel) -- **probed 2026-10-13: feasible** | the driver advertises cooperative kernels on the compute queue group and suggests 1024 / 256 / 64 co-resident work-groups at 64 / 256 / 1024 items; a bounded-spin barrier passed up to those sizes only, with no stale reads and no hang; ~1 us per barrier at 32 groups against 2.6-5.8 us per empty kernel boundary | L | yes, if the layer timeline shows gaps | SYCL itself gives no co-residency guarantee: size the launch to the driver's number or launch through Level Zero; whether 32 groups saturate bandwidth is not measured |

## Overlay v4 with the draft head and time sharing (2026-10)

Overlay v4 back as the base on the current stack (patches 01-27, draft head, exclusive expert tiers, time sharing).

| Change | Measured | Status |
|---|---|---|
| Overlay v4 at `--vram 24` | every check passes on one request, but three concurrent sessions run out of device memory (v4's dense tensors leave less headroom than v2's for the time-shared state) | rejected |
| Overlay v4 at `--vram 23` | all checks pass, three concurrent sessions included; 48.9% of expert blocks in VRAM (v2: 66.9% at 24); vs v2 prefill -9-10% (20K 408 vs 446, 100K 450 vs 490 tok/s), short-prompt decode ~-20% (28-32 vs 39-40 tok/s) | adopted (quality: natural-text NLL ~1.45-1.5 vs ~2.02) |
| Reasoning effort xhigh vs medium (the template's system sentence only) | one prompt, three attempts each: ~4x the tokens at xhigh on both overlays; on v4 the xhigh drawings were also far more elaborate | no change needed |

## Decode on overlay v4: budget and fixes (2026-10-05)

Measured through the server with a per-request split of the engine's decode counters: short prompts, and an agent-style
conversation (a ~52K-token first prompt, then turns of ~1.7K new tokens and a short answer). One server per arm,
A B B A, 120 W.

| Change | Measured | Status |
|---|---|---|
| Budget | short prompts: the layer graphs are ~70% of a step (35.5 of ~50 ms per verify step). After any streamed prompt the reply ran at 20-23 tok/s with the same graphs: ~25 experts per step not in VRAM against ~3, because the prefill borrows a third of the expert tier as staging and, with exclusive tiers, the experts those layers held end up on disk | the map |
| Restore the borrowed layers' VRAM experts before the reply (`FTI_LEND_RESTORE=1`; batched reads, hottest first, 3 s budget) | agent turns at 55K context 22.6 -> 28.7 tok/s (+28%), after a 52K prompt +14-20%; experts per step not in VRAM 24 -> 7-9; 1.6-3 s more on each streamed prompt | **adopted** |
| Keep the borrowed layers inclusive in RAM (`FTI_RAM_LENT_INCLUSIVE=1`) | turns +13%, short prompts -3%, still 11-20 experts per step not in VRAM | rejected |
| Turns through the cache-batched prompt path (`--prefill-decode-max 2048`, no product cap) | out of device resources on a 1.7K-token turn at 52K context | rejected |
| Patch 28: 2-4-column wide Q8_0 matvec (`GGML_SYCL_Q8W_NCOLS=1`) | the verify step's dense Q8_0 was on the stock multi-column kernel: 11.8 -> 9.3 ms per step; short-prompt decode +9% (32.6 -> 35.5 tok/s) | **adopted** |
| Rollback snapshots in the recurrent state's own allocation (the fused state write at T = 2) | exact, no measurable gain (31.5 vs 31.6 ms per step) | rejected |
| Wide one-token Q8_0 MoE matvec for the Q8_0 down layers | no gain (the 34-byte blocks only allow 16-bit loads) | rejected |
| The draft head over the trunk's selected cells (`FTI_MTP_SHARED_CELLS=1`) | the head's dense attention grew with context (1.4 ms per step short, 5.8-6.7 ms at 52-60K); over the ~2K cells the trunk's last attention layer chose: 1.9-2.0 ms; agent turns +7%, short prompts and acceptance unchanged | **adopted** |

| A streamed prompt takes VRAM-resident experts from the tier (`FTI_PF_VRAM=1`, patch 30) | a 1.7K-token turn at 55K context: disk reads 39.4 -> 24.6 GB, prompt 17.3 -> 13.6 s (-21%); a 52K prompt -6.5%; per-layer prefill hashes bit-identical | **adopted** |
| Q8_0 expert-down parts in the SOA layout with their own one-token MoE matvec (`FTI_Q8_SOA=1`, patch 31) | the stock kernel ran one 16-lane work-group per 680-byte row (~85 GB/s): 2.17 -> 0.8 ms per verify step | **adopted** |
| 8 lanes per row for the IQ4_NL / Q2_0 expert kernels (`GGML_SYCL_IQ4_SOA_LPR=8`, `GGML_SYCL_Q2_LPR=8`, patch 32) | 20- and 40-block rows left 38% / 17% of 16 lanes idle: IQ4_NL 3.64 -> 3.0, Q2_0 gate/up 2.61 -> 2.4 ms per verify step | **adopted** |
| Vectorized greedy argmax (temperature 0) | 0.69 -> 0.03 ms per position on the host, same token; together with the two rows above: short-prompt decode +11% (34.0 -> 37.9 tok/s), agent turns at ~55K +6.5% | **adopted** |
| Expert promotions on a second in-order queue (`FTI_PROMOTE_SIDE=1`, patch 33) | identical output; the ~3 ms per step of promotion settle unchanged: no overlap on this driver | rejected (switch off) |
| Victim read-back staged on device and read back on a side queue (`FTI_PROMOTE_D2D=1`, patch 35) | identical placement and replay NLL, swap check clean; promotion settle ~2.8 -> ~1.7 ms per token, wall clock ~-0.5 ms per token (~1.5%, at the noise floor of an in-process off/on alternation), none with two drafts. A 1.6 MB upload takes 125 us and a read-back 116 us, they do not overlap each other, a copy on a second queue hides under a kernel | on in the launcher |
| Warm start of the expert tiers (`FTI_WARM_COUNTS`) | use counts persist across restarts; the next start fills the tiers with the hot experts first (9 s); interleaved A-B-B-A x2: first 500 tokens 16 -> 27 tok/s, a cold 2,500-token run 100.0 -> 87.3 s, later tokens unchanged; VRAM contents verified against the file | on in the launcher |
| Pipelined restore after a streamed prompt | next layer's reads overlap this batch's uploads: 2.43 -> 2.0 s for 2,590 experts | on (`FTI_LEND_RESTORE_SYNC=1` restores the old order) |
| Stale window 256 tokens (`FTI_STALE_TOKENS`) | promotions -18..-25%, swaps -27..-35% (text, code, streamed prompt, MTP), replay NLL equal or better; interleaved pairs show no decode difference (-0.6%) | knob only, default 24 |
| IQ4_NL expert matvec work-group size; staged Q8_0 experts; host time outside the graphs | the IQ4 kernel runs at ~600 GB/s whatever the work-group size; no stock Q8_0 expert kernel in decode; nothing unaccounted outside the graphs | dropped |
| Power cap 160 W vs 120 W on this configuration | prefill +16-23% (20K 434 -> 534, 100K 458 -> 531 tok/s), short decode +5-11% (noisy), decode after long prompts ~equal | information (the cap is the operator's choice) |

Open from this round (before `FTI_PF_VRAM`): a short streamed turn's prefill still swept every expert from disk (a 1.7K-token turn at 55K
context takes 14-17 s); the restore reads at ~2 GB/s and could overlap reads with uploads; ~2 ms per short-prompt step
is spent outside the decode timers.

Profile of a 20K prefill on this configuration: the MoE step is launch-bound -- ~35 s of wall time for ~11 s of
kernels, because every expert's rows of every chunk go through a separate dequantize -> convert -> gemm (~98K expert
matmuls for 20K tokens). A grouped MoE kernel (one launch per layer and chunk) is the largest prefill lever left;
promotions per layer per token stay at 2 (1 and 3 measured slower).

## Expert-down mid tiers and Swift 1.5 (2026-10-06)

Overlay v4 keeps expert down at IQ4_NL on 43 layers and Q8_0 on five. The mid tiers keep 4-bit down only where ISTA's
GSQ-RCO IQ3_XXS search does (18 layers) and use the base Q2_0 elsewhere, so more experts fit in VRAM. Same engine and
flags, 160 W, one server per arm. Replay NLL: a fixed 8K-token text, 128 replayed tokens.

| Layout | Experts in VRAM | Short decode | Agent turns at ~55K | Replay NLL | Status |
|---|---|---|---|---|---|
| v4 | 48.9% | 40.0 tok/s | 32.5 tok/s | 1.76 | reference |
| M2: IQ4_NL x13 + Q8_0 x5 + Q2_0 x30 | 59.5% | 44.1 (+10%) | 38.9 (+20%) | 2.09 | faster, large quality loss |
| M1: IQ4_NL x18 + Q2_0 x30 | 61.0% | 46.2 (+15%) | 41.2 (+27%) | 2.01 | faster, large quality loss |

Swift 1.5 (a fine-tune of the same model that targets shorter reasoning) runs unchanged on this engine with the
original model's draft head (acceptance unchanged, ~0.66) and tokenizer (identical). In the same three layouts it was
6-9% slower in short decode than the original weights (its routers are F32; not yet profiled). Thinking tokens on one
drawing prompt at xhigh, three samples each: v4 layout 53K (original 47K), M2 18.7K (24.5K), M1 12.3K (24.6K).

## Slimming (2026-10-14)

Tag `v0.4.0` keeps every experimental switch. Removed since, with their measurements: `docs/dropped-features.md`. Every behaviour this fork adds is now behind a switch, default off; the launcher turns the adopted ones on. Verified against `v0.4.0`: greedy output identical on three prompts, replay NLL identical, decode speed equal (24.83 / 25.02 vs 24.99 / 25.17 tok/s), backend tests and the server smoke and stress checks all pass.

## Upstream merge and llama.cpp rebase (2026-10-15)

The engine is merged with upstream QwFNfer master (2026-10-03: Windows support, the io worker pool, io_uring fixes, CI, attached files) and the ggml-sycl series is rebased onto llama.cpp master `a0e6dc7` (2026-10-14); patch 23 is gone (llama.cpp has its own AVX2 Q2_0 dot product). Against the previous build: backend tests pass, decode speed equal, replay NLL over 8 texts +0.1% (within noise), server smoke and 3-session stress pass. Upstream SYCL work that overlaps this series or its ideas (grouped MoE GEMM, Q8_0 wide-load MMVQ, more fusions, sparse FA) is still to be compared.


## Upstream's ops in place of ours (2026-10-15)

| Experiment | Result | Status |
|---|---|---|
| llama.cpp's Q8_0 kernels (#29186) instead of patches 18-21 + 28 | one column: upstream's ESIMD kernel on f32 activations ~1e-7 relative error per matvec against ~1.2e-2 for ours (q8_1 activations), plain decode equal, 16-text NLL +0.12% (SE 0.18) vs a summation-order control's +0.03%. Two columns (the MTP verify step): upstream's wide-load MMVQ makes the layer graphs ~6% slower (623-627 / 918-920 vs 587-588 / 886-887 us); a first "+5% decode" reading was expert-I/O noise | **19-21 dropped; 18 + 28 kept** for 2-4 columns (one column on upstream's kernel: `GGML_SYCL_Q8W=1 GGML_SYCL_Q8W_NCOLS=1`, 19-21 gone) |
| llama.cpp's DSV4_HC_PRE (engine `FTI_HC_PRE_OP`) instead of patch 14's stream-mean fusion | decode layer graphs identical (recurrent 587-588 vs 587 us, attention 886-887 vs 885 us); 38K prompt dense graphs 27.0 / 26.3 vs 31.5 / 28.0 s; `test-backend-ops` 18/18 | **adopted** (patch 14 keeps only the bf16 matvec's SiLU epilogue) |
| llama.cpp's LIGHTNING_INDEXER (engine `FTI_LIGHTNING_IDX`) instead of the indexer's matmul + patch 16's head sum | decode / verify steps: attention layer graphs 885 -> 864 us, launch 458 -> 440 us; prompts: +4-5 s dense on 38K, +25 s on 100K (a sub-group per (query, block) pair against the matmul engines); with HC_PRE, NLL over 8 texts -0.03% (SE 0.21) | **adopted at decode (`=1`)**; prompts keep patch 16 |
| llama.cpp's DSV4_HC_POST (engine `FTI_HC_POST_OP`) instead of OUT_PROD + ADD | loses the fused combine + norm kernel (patches 04/06/11): recurrent 593-611 vs 587 us, launch +12 us per graph | rejected, code removed |
| A streamed prompt lends only what it needs (`FTI_LEND_FIT`; the lendable tier as one buffer per layer) | 1.7K-token prompt lends 4.1 instead of 7.8 GB and reads 28.5 instead of 31.7 GB; agent turns at 52-61K context through the server (10 per side): prompt 15.0 -> 13.6 s mean, restore ~2.2 -> ~1.0 s, replies 28.5 -> 31.1 tok/s; 38K / 100K prompts in passes without an allocation failure (>= 1.3 GB free at every pass's end) | **adopted** |
| `--vision-gpu` after a long conversation | an image after a 61K-token agent conversation ran the device out of memory (33.56 of 34.24 GB in use; the process exits), on the deployed stack too: the tower's scratch came from the decode reserve. Fixed: every GPU encode borrows 3 GB from the tier first (the weights are staged per image) (`FTI_VISION_LEND_MB`; the SYCL free-memory query said >= 2 GB free at 0.68 GB, so it cannot gate this), the arena is freed after each image | **fixed** |
| `FTI_PREDICT_CUR2` at 80K context | with 17.33 / 17.68 tok/s, without 16.55 / 17.04 (layer graphs 26.3 vs 28.4 s per 1,000 tokens) | **keep** (was open: misses cost more at long context, but it still wins) |
| `--spec-depth 0` | 24.77 / 24.80 vs default 25.01 / 25.53 tok/s: without the layer-0 prefetch the expert I/O grows (26.9 vs 20.9 s per 2,500 tokens) | **keep the default** |
| The slimmed stack end to end (2026-10-16, vs the deployed one, A-B-B-A through the server) | agent turns at 52-61K: prompt 14.14 -> 11.36 s, replies 28.2 -> 29.2 tok/s; 16-text NLL +0.03% (SE 0.18); soak 4 x (3-session stress + images) passes | ready to deploy |

## The remaining decode levers sized (2026-10-19)

Measured with diagnostic builds that are not part of the series: a ggml-sycl switch that runs every small "glue" span of
a decode graph again (bit-identical outputs, so the slowdown is what those launches cost) or times every span, and an
engine trace of every pass's routing plus both expert tiers' contents before and after each streamed prompt.

| Experiment | Result | Status |
|---|---|---|
| What the small glue kernels cost (elementwise, norm, copy, gather, sort: ~1,300 launches per token), the decode replay as configured, 1,500 tokens, 8 interleaved arms | ~3.0 us of GPU time per glue launch, linear in reruns, replay NLL identical in every arm; all glue <= ~4 ms per token (~15% of a short-prompt token), far below the ~10 ms a kernel trace had suggested | a persistent megakernel is not worth it; targeted fusions of the most frequent glue could return ~1-2 ms per token (4-8%): idea |
| What grows with context (short vs 60K prompt) | per call the lightning indexer 63 -> 130 us and the top-k selection 21 -> 64 us (both linear in context); the sparse decode attention flat beyond ~2K context | ~0.7 ms per token at 60K (~2-3%): low priority |
| Seeding the expert tiers from an agent turn's prompt (its most used experts per layer forced into VRAM), replayed through the tier rule on 23 traced turns | no fewer misses (7.3-7.5 vs 7.4 per step), more RAM-served lookups; even an oracle seeded from the reply itself cuts misses only 13% at 64 experts per layer | rejected |
| The lend after a streamed prompt | the lent layers come back refilled from the RAM tier first, and the restore of their former residents stops when the tier is full: 550-960 VRAM residents per turn replaced by colder ones, the reply's first ~20 steps see ~2x the misses | kept: the cost is ~0.2 s per 100-200-token reply; restoring every former resident would cost 0.4-0.6 s of time to first token |

Conclusion: decode is within roughly 10-15% of what software can reach on this card without lighter weights or more host
memory (the experts that miss VRAM come off the NVMe).

## Decode glue fusions, round 1 (2026-10-19)

From a dump of the decode layer graphs as ggml-sycl runs them (the span each loop pass launches): 63 kernel launches per
recurrent layer and step at two positions, about 25 of them small glue. Patch 37 merges the glue common to every layer
into its neighbours (switches in `docs/PARAMETERS.md`), each fused kernel writing every output the kernels it replaces
wrote, with the same expressions in the same order.

| Experiment | Result | Status |
|---|---|---|
| Exactness: decode logits hash over every position of a 300-token replay (VRAM tier frozen so expert placement does not depend on timing), draft head and plain | identical with each switch alone and all on; two base runs identical; `test-backend-ops -o DECODE_GLUE` 27/27 | exact |
| Launches per layer and step at two positions | recurrent 63 -> 54, attention 89 -> 80, PLE layers 105 -> 95, draft head 75 -> 65 | -- |
| Speed, short prompts through the server (same binaries, switches off / on / on / off, 6 requests per side) | layer graphs 30.04 -> 29.07 ms per step (every run inside 29.96-30.13 vs 29.00-29.16); decode 37.0 -> 38.0 tok/s | **adopted in the launcher** |
| Speed at 53K context (the same 1,000 replayed tokens after a 52K prompt, off / on / on / off) | layer graphs 25.19 -> 24.71 s per 1,000 tokens (-1.9%); wall 14.9 -> 16.2 tok/s, most of it a lower expert-read wait not attributed to the patch | -- |

A removed launch was worth ~1.9 us here, below the ~3 us a rerun of the same kernels costs. What is left of the glue
(the DeltaNet conv and its state copies at two positions, the DeltaNet gates and gated norm, the late-fold weights copy,
the routing ids' copy into the readback pack, the attention mask chain) is estimated at another 1.5-2%.

## Decode glue fusions, round 2 (2026-10-20)

Patch 38 merges three more groups (switches in `docs/PARAMETERS.md`): the DeltaNet conv of a 2-4-position step (the
concat with the state, the new state and rollback copies, the conv and its SiLU), the indexer's mean pool, and the
cell mask. Measured against round 1 on.

| Experiment | Result | Status |
|---|---|---|
| Firing in the real graphs (span dump) | at first only the pool fused: the graph allocator gives the conv's output, and the mask's f16 output, the memory of an input that is dead by then, and the overlap checks declined. test-backend-ops cannot show this (every tensor gets its own memory). Fixed: the conv accepts the exact alias (each work-item reads its channel's inputs before writing the same addresses), the mask runs as one work-group (all reads, a barrier, all writes) | fixed |
| Exactness of the conv (decode logits hash, draft head) | the first kernel summed the taps in a runtime-bound loop and changed the hash; replay NLL moved 1-2% either way through the draft acceptance and routing. Written as the stock kernel's unrolled 4-tap loop it is bit-identical, as is a copies-only mode (`=2`) | exact (mode 1) |
| Exactness, all three on | hash identical, draft head and plain; `test-backend-ops -o DECODE_GLUE` 41/41 | exact |
| Launches per layer and step at two positions | recurrent 54 -> 51, attention 80 -> 69, PLE layers 95 -> 92 (the 9-column PLE conv is not taken) | -- |
| Speed, the same 1,500 replayed tokens, round 1 / rounds 1 + 2, A-B-B-A | layer graphs 28.20 -> 27.56 s (-2.3%); at 53K context -2.6% (measured with the first conv kernel: the same launches) | **adopted in the launcher** |

Lesson: replay NLL does not separate a rounding change from a bug; the logits hash and a dump of what actually fused do.
Left: the late-fold weights copy, the routing ids' copy into the readback pack, the DeltaNet beta sigmoid, the gated norm
(its reduction order), the PLE conv.

## Decode round 3 (2026-10-20)

Three of the levers sized above, each behind its own switch on a branch and measured against rounds 1 + 2 on: the
promotion settle after the next layer graph, the routing read queued behind the graph, and a verify step's matvecs
of one input as one launch. Exactness: the decode logits hash over a 300-token replay, with promotions frozen
(`--promote 0`) and, since two base runs gave the same hash, also with promotions on as served. Speed: 1,500 replayed
tokens as served, 3 interleaved runs per arm, the sum of the engine's timed decode parts (base 36.40-36.47 s; wall
time moves ~4 s between identical runs with the expert reads).

| Experiment | Result | Status |
|---|---|---|
| Matvecs of one input as one launch (patch 39 + `FTI_MMV_ADJACENT`). The groups that share an input sit far apart in the graph (a DeltaNet layer's qkv is node 39, its gate node 74); one concatenated weight in the engine would hand their consumers strided views at two positions, which need copy kernels of their own. So the engine adds each group next to each other and ggml-sycl runs adjacent q8_0 matvecs of one input as one launch | hash identical (draft head and plain, promotions off and on; the node order alone too); `DECODE_GLUE` 50/50, `MUL_MAT -p q8_0` 106/106 with it on. Loop passes per layer and step at two positions: recurrent 51 -> 49, attention 69 -> 66, PLE layers 92 -> 90; with the input quantization each merged matmul also drops, ~216 kernels fewer per verify step. Timed parts -0.8%, layer graphs 27.24 -> 26.89 s (-1.3%) | **adopted in the launcher** |
| The promotion settle after the next layer graph (`FTI_SETTLE_LATE`) | exact; settle 2.92 -> 0.18 s but layer graphs +2.65 s: the next graph's late fold needs the uploads either way. -0.2% | dropped (`dropped-features.md`) |
| The routing read queued behind the layer graph (`FTI_PACK_ASYNC`); skipping the read is not exact (it is how the host learns the routing) | exact; readback 1.01 -> 0.06 s, layer graphs +0.7-1.5 s: the cost was the copy, not the wait. ~0 | dropped (`dropped-features.md`) |

bf16 and f32 matvecs at two positions run through oneDNN and are not merged. The software levers left are ~1% each:
the rest of the glue, the indexer and its top-k at long context, the shared expert's gate + up + SwiGLU as one kernel.

## Decode round 4 (2026-10-20)

The three levers left after round 3, as patch 40 with six switches, measured against v37 (rounds 1-3 on). Exactness as
in round 3 (the decode logits hash: promotions frozen, plain decode, promotions on); speed as the sum of the engine's
timed decode parts over 1,500 replayed tokens (3 interleaved runs per arm) and over 1,000 replayed tokens after a 52K
prompt (2 per arm).

| Experiment | Result | Status |
|---|---|---|
| A fused IQ4_NL gate + up + SwiGLU for the routed experts | not built: only layer 2 has IQ4_NL gate/up (the others are Q2_0, one launch since patch 08), ~14 launches per step | -- |
| The expert down projections at two positions: a quantization and a launch per token (`GGML_SYCL_MMID_SMALL_T`) -> one each (`GGML_SYCL_MMID_SOA_T`), plus the shared expert's SwiGLU inside patch 39's launch (`_FUSE_MULTI_MMV_GLU`) | exact; -0.8% (layer graphs -1.0%) | **adopted in the launcher** |
| The indexer at 1-4 queries (`GGML_SYCL_LIDX_DECODE`) and the deterministic top-k's emit (`GGML_SYCL_TOPK_SCAN`) | exact; per call at 15,000 blocks x 2 queries: indexer 63 -> 43 us, top-k (k 513) 54 -> 22 us; short -0.2%, 52K -1.1% (layer graphs -1.5%) | **adopted in the launcher** |
| The late fold's weights CONT and the routed ids' copy into the readback pack folded into the kernels that read them (`_FUSE_MOESUM_W`, `_FUSE_PACK_IDS`) | exact; -0.4% (layer graphs -0.6%) | **adopted in the launcher** |
| All six | short -1.3% (layer graphs -1.7%), 52K -2.1% (layer graphs -3.0%); `test-backend-ops` DECODE_GLUE 75/75, LIGHTNING_INDEXER 222/222, TOP_K 539/539 | -- |

The indexer is still ~7x off its bandwidth bound at long context (43 us for 3.8 MB of keys): keeping the stock kernel's
per-score order (a 16-lane reduction per head) is what keeps it bit-identical.

## The indexer in another summation order (2026-10-20/21, shelved)

Patch 40's indexer keeps the stock kernel's per-score order (a 16-lane reduction per head) to stay bit-identical, which
leaves it ~7x off its bandwidth bound at long context. Patch 41 drops that constraint: 4 lanes per key row below 5,120
blocks, 1 lane from there on, each summing its dimensions in order. The scores reach the output only through the block
selection, whose indices are then used in index order: with fewer blocks than the 513 selected (contexts under ~2K
tokens) nothing can change, and above that only a near-tie at the 513th place can pick another block. Drift measured
against patch 40's kernel (`GGML_SYCL_LIDX_CHECK`, and every scored position's logits against a saved run).

| Experiment | Result | Status |
|---|---|---|
| Time per call, 2 queries, patch 40 -> 41 | 768 blocks 7.0 -> 5.9 us, 3,072 12.1 -> 6.3, 5,000 17.0 -> 7.5, 8,000 23.6 -> 9.5, 15,000 43.1 -> 10.2 | -- |
| Short context (300 replayed tokens) | decode logits hash identical | -- |
| Both kernels on the same live inputs, 1,000 decode tokens at 52K (15,480 query rows) | 2 of ~7.9 M selected blocks differ (one in each of two rows); largest score difference 6.9e-5 | -- |
| Greedy decode, 300 tokens after a 52K prompt | identical text (another expert placement, `--vram 21` with patch 40's kernel: differs from token 38) | -- |
| Replayed logits, 1,000 tokens after a 52K / 75K prompt, against patch 40's kernel | first 83 positions identical at 52K; after the first flip the logits diverge as much as with another expert placement (top-1 agreement 79.9% vs 76.7% at 52K, 91.7% vs 92.1% at 75K; KL 0.61 vs 0.64, 0.37 vs 0.39). With the draft head, a changed draft regroups the later positions into one- or two-position steps, which compute with different kernels; MoE routing near-ties do the rest. Replay NLL moves with placement alone by several percent (52K: 3.757 / 3.802 / 3.778; 75K: 0.782 / 0.725 / 0.694) | within the run-to-run variation production already has |
| Decode, 1,000 replayed tokens after a 52K prompt, per step, 2 runs per arm (twice) | layer graphs -0.9% and -0.5% | -- |
| First decode step of a process (5-token prompt, 2 replayed tokens), per attention graph | patch 40's kernel 11 ms, patch 41 92 ms: ~1 s once per process (warm driver compiler cache: not compilation); a slim form (lanes 1 and 4 only, the dimension loop not unrolled) 18.5 ms | -- |
| The slim form against patch 40's kernel, per attention graph | 792 vs 784 us at short context; ~1,046 vs ~1,066 us at 52K (~0.7% of layer-graph time; the 52K pair from two windows) | **shelved 2026-10-21** (`dropped-features.md`): not enough gain for the code it adds |

## The prompt refill before verify steps (2026-10-21)

After a streamed prompt borrows part of the VRAM expert tier, `FTI_LEND_RESTORE` refills the borrowed layers with what
they held, before the next decode. The refill ran only at the start of a prompt call that is not streamed: with the
draft head the decode goes through the verify-step entry, which never ran it. It therefore ran only when the
prompt-boundary checkpoint (`--prefix-cache-boundary`, histories of 4,096 tokens or more) split a prompt and fed its tail
as a short pass; a streamed prompt (over 512 new tokens) with a shorter history, or any prompt with the boundary
checkpoint off, left the lent layers depleted. Found while measuring the prefix cache's cost on agent turns (a 52K
conversation + 5 turns, 3 runs per arm).

| Experiment | Result | Status |
|---|---|---|
| Boundary checkpoint off, before the fix | turn prompts 12.0 -> 9.5 s, but expert misses 4.8 -> 7.7 per step and reply decode 32.1 -> 27.1 tok/s: the refill no longer ran | -- |
| The fix: the verify-step entry runs the pending refill too | with the checkpoint off, misses 4.7 per step again; per agent turn (prompt + reply) ~16 s in every configuration: the refill costs 1-2 s wherever it runs and pays back only over replies longer than ~400 tokens | **adopted** (the refill no longer depends on how a prompt was split) |
| What the boundary checkpoint costs | ~1 GB device-to-host per turn at 52K inside the prompt (0.4-1.2 s), 0.5-0.8 GB of host memory pushed to swap per long conversation; it helps only when a later request diverges inside the held sequence (regenerate, edited message, a client that re-renders the reply); the server already reuses a reply whole, reasoning included | kept on |


## Expert down at IQ4_NL on every layer (2026-10-21/22)

Overlay v4 keeps expert down at Q8_0 on five layers (2, 4, 30, 46, 47), as Unsloth's UD-Q3_K_XL does; their UD-Q2_K_XL
and bartowski's low tiers use IQ4_NL on all 48. Measured on Swift 1.5 in the v4 layout, same engine and flags, 160 W,
`--vram 22`, draft head on: natural-text NLL over 8 texts (2,000-token prompt + 1,024 replayed tokens each, against v4),
decode as served on a short prompt + 1,500 replayed tokens and on 52K + 1,000, each pair of arms in one sitting. The
dense rows take the types UD-Q2_K_XL gives those tensors (Q5_K: attention q / output / gate / qkv and the shared
expert's gate / up; Q6_K: attention k / v, `ssm_out` and layer 2's; the shared expert's down and the hyper-connection
mixers stay Q8_0), re-encoded from Q8_0 without an importance matrix (`gguf_requant`'s `dense5` rule is the same
selection, with k / v at Q5_K).

| Layout | Natural-text NLL vs v4 | Decode vs v4, short / 52K | Status |
|---|---|---|---|
| v4, expert down IQ4_NL on all 48 layers (2.1 GB less to read) | -0.2% (SE 0.15), KL 0.0045 | +5 to +15% / +5 to +17% (the disk wait varies between sittings; GPU graph time -2%) | **adopted**: the preferred layout |
| ... + dense at UD-Q2_K_XL's types, LM head Q4_K | +1.7% (SE 0.26), worse on 8 of 8 | +6 to +14% / +17 to +22% (GPU graph -6%) | rejected: quality |
| ... + the same dense cut, LM head kept at Q6_K | +0.9% (SE 0.36), worse on 6 of 8 | +14% / +25% | rejected: quality |

The dense cut does not grow the VRAM expert tier (`--vram` sizes the tier); its gain is the dense matvecs' time.

## i-quant model, llama.cpp 81a22ce port (2026-11-30 / 12-01)

A 76 GB qwen4exp GGUF with IQ2_XXS/XS/S + IQ3_XXS/S expert gate/up, Q2_0 + IQ4_NL expert down and IQ4_XS/BF16/F32 dense
(a GSQ-RCO IQ3_XXS fine-tune), speculation off, a 119-request benchmark (agent tool loops, 90 short knowledge questions,
summaries and a 48K-token document), every answer and vision check passing throughout. Engine time from `FTI_REQ_PROFILE`.

| Change | Measured | Status |
|---|---|---|
| Port to llama.cpp 81a22ce: SOA experts in `mul_mat_vec_q_id_supports_type` (09/17/31) | upstream's new type gate sent every SOA MoE matmul to the per-expert host-wait fallback: decode layer graphs 39.1 -> 23.8 ms/token | adopted (fix) |
| Expert reads through the page cache (`FTI_DIRECT_IO=1` restores O_DIRECT) | device reads 740 -> 488 GB, benchmark 948 -> 796 s | adopted |
| The launcher sets `FTI_RAM_EXCLUSIVE` (it was a deployment export) | inclusive tiers had mirrored VRAM in RAM: 796 -> 683 s, decode I/O 9.8 -> 3.1 ms/token, device reads 488 -> 200 GB | adopted |
| `choose_victim(lp, claim)`: an admission check looks without claiming | a kept victim lost its device-layout flag (NaN logits or a double conversion on promotion); found through `FTI_ADMIT`; replay hash unchanged | adopted (fix) |
| Patch 43, fused i-quant MoE gate + up + SwiGLU (`GGML_SYCL_MOE_IQ_GLU=1`) | bit-identical at one token (decode logits hash; 2-4 tokens not yet exercised); layer graphs recurrent 459 -> 432 us, attention 617 -> 590 us | adopted |
| `KMP_BLOCKTIME=1` (was 0) | a lone CPU expert 345 -> 220 us; decode CPU experts 1.9 -> 1.0 ms/token; 10 ms slowed the layer graphs 11% | adopted |
| `FTI_CB_TIER1=1`: a short prompt's VRAM experts in one graph per layer | short-prompt prefill 155.5 -> 142.5 s, MoE graphs 55.6 -> 39.7 s | adopted (engine default since 2026-12-01, no switch) |
| `FTI_PF_ADMIT=1`: prefetch admission by decayed use count | RAM evictions halved, no net gain | dropped 2026-12-01 (`dropped-features.md`) |
| `FTI_EVICT=lfu` | 706 s against lru's 683 | rejected; the server switch dropped 2026-12-01 (fti-gen keeps `--evict`) |
| Page-cache drop of tier-admitted experts (`posix_fadvise DONTNEED`) | 230 vs 200 GB read: the cache emptied on long decodes | rejected |
| Smaller pinned RAM tier for a bigger page cache (`--ram 6`, `3`) | 719 s / 850 s against 683: the recency-filled tier spreads misses over the whole expert set | rejected |
| TinyLFU admission with per-layer scratch slots (`FTI_ADMIT`) | 724 / 704 s against 683: exclusive tiers had already removed most decode churn | rejected |
| SYCL graph replay of the decode layer graphs (patch 42) | bit-identical, host submission 326 -> 16 us per graph, no gain (GPU-bound) | shelved (`dropped-features.md`) |
| Expert reads overlapped with the VRAM term (short prompts) | 142.8 vs 138.7 s | rejected |
| Promotions per layer 1 / 3 (default 2), `--vram 25`, `--ram 13` | within 1% (the VRAM tier stays at 22.9 GB with `--vram 25`) | rejected |

Standing (same day, same benchmark): this engine 652.8 s, decode median 30.9 tok/s; a reference engine with its own kernels
on the same GGUF 431.8 s, 44.1 tok/s. Per decode token: layer graphs ~24.7 ms (reference engine: the whole token ~22.7 ms),
expert I/O ~3, promotion settle ~2 (PCIe upload time), host ~1.3, head ~1.1, CPU experts ~1. Short prompts ~1.2 s each
(expert reads 0.37, uploads of non-VRAM experts 0.33, MoE graphs 0.33): the uploads are PCIe-bound.

### Decode round against the reference engine's own timings (2026-12-01)

The reference engine's switches for a per-window decode breakdown and per-stage GPU clocks gave its token as ~18.9 ms of
GPU work (MoE on resident experts 4.2, hyper-connection reads + router 3.1, the DeltaNet projections ~5.1), ~3.2 ms of the
GPU waiting on CPU-computed misses (9.5 of 10 experts per layer VRAM-served, ~24 experts per token on the CPU), head 1.1.
Ours had the same order of dense matvec time but ~8 ms per token of GPU idle while the host handled the routing, the
misses and the promotions after each layer graph. Bench wall moves +-10% with the length of the answers (identical
engines: 607 vs 698 s), so the rows below compare decode ms/token from the request profile, not wall.

| Change | Measured | Status |
|---|---|---|
| Warm start ranks by lifetime use counts (warm file v2) | the decayed counts had left half the experts at 0: tiers started at 10,448 / 236 of 13,649 / 5,979 slots, now full; first-20-request prefill unchanged (those prompts are disk-read-bound) | adopted |
| Late fold: empty rows as expert id -1, patch 44 (the fork's MoE kernels skip a -1 slot) | layer graphs 24.6 -> 23.4 ms/token; logits hash unchanged | adopted |
| VRAM tier fitted by bisection (was 4% steps) | 13,649 -> 13,835 blocks at `--vram 24` | adopted |
| Decode MoE split: VRAM experts in a second graph, routing read through an event (`FTI_SPLIT_MOE=0` off) | decode 32.9 -> 30.5 ms/token; a repeated 512-token request 36.2 -> 40.1 tok/s (predictor off); hash unchanged | adopted |
| Next-layer predictor off by default (`--spec-depth N` re-enables) | decode +3-5%; the decode I/O wait unchanged without its reads | adopted |
| Staleness window 256 decode tokens (was 24) | promotions -28%, settle 3.7 -> 2.5 ms/token, CPU experts 0.8 -> 1.6, decode 30.1 -> 29.4 ms/token | adopted |
| `--ram 13` (was 11) on this box | decode 30.0 -> 29.5 ms/token, decode disk reads 73 -> 47 GB, prompt-batch reads 99.5 -> 65 GB | deployment value |
| BF16 hyper-connection projections as Q8_0 (as the reference engine does) | decode graphs unchanged, short prompts +2.9 s, NLL +0.7% | rejected (`dropped-features.md`) |
| Promotion settle after the next layer's routing event (no device sync after A2) | settle 2.4 -> 0.2 ms/token, layers +1.9; decode A-B-B-A (off / on / on / off) 29.7 / 29.0 / 29.2 / 29.2 ms/token, and lower in all four earlier bench pairs | adopted |
| Shared expert in A2 | no gain in replays | rejected (`dropped-features.md`) |
| Global (layer, expert) ranking for the tiers instead of per-layer | offline: 90.2% vs 89.7% of routed uses in VRAM | not built |

### Long prompts (2026-12-01, afternoon)

A 48K prompt took 88 s against the reference engine's 44. Measured with fti-gen's full prefill split (12,288 and 49,152
synthetic token ids) and a MUL_MAT_ID micro-benchmark at prompt shapes (6,144 tokens, 512 experts, 10 used, ~120 rows
an expert).

| Change | Measured | Status |
|---|---|---|
| PLE row pages hinted (WILLNEED, 8 threads) before the host gather (`FTI_PLE_WILLNEED=0` off) | the gather was 5.0-6.5 s of a 12K prefill, untimed: 1.35 s; 12K prefill 29-31 -> 26-27 s | adopted |
| `GGML_SYCL_MMID_SCHED=3`: the grouped dequant-GEMM for wide expert slices (> 64 rows; per-expert loop before) | IQ2 gate 23 -> 13 ms, IQ3_S 23 -> 9.6, IQ4_NL down 24 -> 5.6; 48K: MoE 30.1 -> 25.0 s but dense graphs +3 s (unexplained, seen twice), net 84.9 -> 82.4 s; benchmark's real 48K prompt 81.9 -> 78.9 s | adopted (launcher) |
| Patch 46 (Q2_0 in the fused dequant-GEMM), patch 47 (Q2_0 in its ESIMD grouped kernel) | Q2_0 down 16.0 -> 13.5 -> 5.0 ms a chunk; NMSE vs CPU unchanged | adopted |
| The XMX gather off for the i-quant gate/up types (`GGML_SYCL_XMX_GATHER_TYPES`) | no change: at ~120 rows an expert neither path ran (the per-expert loop did) | not needed |
| Patch 45 (OUT_PROD 3-D range) | exact; no prefill change | rejected (`dropped-features.md`) |

48K synthetic prefill now: dense graphs 39.7 s (GATED_DELTA_NET's sequential recurrence ~26% of a DeltaNet layer's,
~2x the reference engine's; the hyper-connection glue), MoE 25.0 s (the IQ2 gate/up types still on the joint_matrix
kernel, 13 ms against IQ3_S's 9.6 on the ESIMD one), expert reads 8.3 s, PLE 5.4 s, warm-up 2.6 s.

### The draft head on the Swift model (2026-12-01)

The base model's MTP head (Unsloth's shared-Q8_0, experts re-encoded to Q2_0, `scripts/b70/build-mtp-head.sh`) on the
Swift GSQ-RCO IQ3_XXS trunk, Latin-script draft vocabulary (74,557 ids), one draft a step. The reference engine runs the
same base head on this model (77% of drafts accepted in production).

| Change | Measured | Status |
|---|---|---|
| The head on today's engine (split MoE, deferred settle, late fold untried under a verify step before) | drafts accepted 75-85% (essay / code / code at t=0.7); but a verify step cost 49-53 ms against ~25 for a plain token: 35 tok/s with the head against 40 without; bench 602 s, 29.2 ms/token (plain 526-551 s, 29.0-29.6) | the step cost below |
| Per-kernel cost of a verify step (unitrace, warm replay, 256 tokens) | the Q2_0 down projections (half the layers) ran the per-expert loop at two positions: each expert dequantized to F16, then a GEMM, ~8 ms a step (513 dequant launches). Patch 01's per-token loop hands the one-token path token views, but the rebased tree's gate reads its operands from `dst->src`, which still named the two-position tensors | patch 48 |
| Patch 48: the token's `dst` names the views | layer graphs at two positions 881 -> 556 us (recurrent), 1066 -> 781 us (attention), 1.3x a one-token graph; warm replay 29.2 -> 38.0 tok/s (plain 31.7); server essay / code / code-t07 47.1 / 40.6 / 46.0 tok/s, 512-token hot set 46.6-47.9 (plain 40.1); bench **493 s, decode 21.9 ms/token**, every answer correct | **adopted** |
| The split MoE at two positions (`FTI_SPLIT_MOE=0`) | 881 vs 887 us a recurrent graph: neither helps nor hurts the verify step | unchanged |

What an extra position still costs (unitrace, per step): the IQ gate/up experts +2.6 ms (each position's own), the
Q5_K/Q6_K dense matvecs +1.3, IQ4_XS dense +1.0, the router's f32 GEMM +0.8 (MKL splits it in two kernels at two
columns: 9 -> 25 us a layer), attention +0.7, the down projections +1.1; ~8 ms of kernels against ~12-15 ms measured.

| Change | Measured | Status |
|---|---|---|
| Patch 49: the routers' F32 GEMM on patch 05's wide-load matvec at 2-4 columns (one column stays on oneMKL) | warm replay with the head 38.0 -> 39.4 tok/s, layer graphs unchanged (553 / 790 us); server essay / code / code-t07 48.7 / 50.2 / 46.7 tok/s (47.1-47.5 / 40.6-42.5 / 43.8-46.0 before, within the run spread); no F32 mmvw launch in a plain replay | adopted (small) |
| Two drafts a step (`--mtp-drafts 2`, `FTI_DRAFT_COST=0.45`: an extra position measured ~0.48 of a plain step) | the cost model keeps one draft on essay and code; code at t=0.7 takes two: 2.16 tokens a step but 48.8 ms a step, 44.4 tok/s against 46.7 with one | rejected: one draft |
| Reference decode hash (replay, warm start off, 384 positions) | moved c8317431a2a4ff9b -> **06d1598c2189526f** (deterministic, NLL 0.1646 -> 0.1647). Bisected by rebuilding: the gap16-era tree gives c8317431; + patches 46/47 065b10623d2a89e5 (with Q2_0 off the grouped path c8317431 again); + patch 48 06d1598c; + patch 49 unchanged; patch 45 exact. The replay's prompt is 8 tokens (`--prompt` takes token ids), a MUL_MAT_ID batch both patches route on purpose (Q2_0 grouped; 2-8 tokens per token on the fused kernel); one-token decode is untouched. Env bisection had been void: the launcher exported most switches unconditionally, a caller's 0 ignored -- every export now defaults (`X=${X:-v}`) | new reference |
| Two and three drafts with the per-T graph stash big enough (`FTI_GRAPH_STASH_MB` 1024 / 1536; the 256 MB default parks ~29 graphs of 8.7 MB: "graph stash full ... (T=3) not kept", every T change rebuilt the layer graphs) | a third position still cost ~+12 ms a step: unitrace at three positions (replay drafts, `fti-gen --multi-test 3`) showed the MoE weighted sum as a multiply + nine adds and the layer outputs copied, both limited to two positions in the engine, and the router chain unfused after them | the engine limits below |
| The fused MoE weighted sum and in-place layer outputs up to a verify step's positions (were `T <= 2`) | three positions: glue 4.5 -> 3.3 ms a step (`bin_bcast` 827 -> ~18 launches), the router back on one kernel; layer graphs 665 / 1004 -> 619 / 963 us, four positions 745 / 1175 -> 708 / 1138 us, replay with four tokens a step 50.4 -> 54.6 tok/s; reference hash unchanged (one and two positions untouched). Server, 2 drafts, `FTI_DRAFT_COST=0.3`, 1 GB stash: 2.33-2.57 tokens a step at 42.7-43.4 ms (hot), engine-side ~55 tok/s against ~50.6 with one draft | adopted |
| Two drafts a step, `FTI_DRAFT_COST=0.3` (benchmark, 1 GB stash) | decode 21.7 -> 19.2 ms/token against one draft, wall 498 -> 466 s, every answer correct, no device OOM on the long prompts | **adopted: launcher `--mtp-drafts 2`, server default cost 0.3** |
| Shared compute buffer per step width for the cached decode layer graphs (`FTI_GRAPH_ARENA`, default on) | one arena per T replaces 48 per-layer buffers (6-9 MB each), so every width's graphs stay cached under the default stash budget (no "graph stash full"); reference hash identical on and off, graph times unchanged. Two allocator traps on the way: `ggml_gallocr_alloc_graph` reuses the previous graph's plan by node index when the counts match (planned with `ggml_gallocr_reserve` first), and keeps a planned tensor's old address on a re-plan (the arena's tensors cleared first): both crashed the first try | **adopted** |
| The defaults alone (launcher, no extra env) | benchmark decode **18.7 ms/token** (14,566 tokens; wall 495 s, longer answers than the 466 s run), every answer correct, reference hash 06d1598c2189526f | -- |

### Long prompts, second look (2026-12-01, evening)

| Change | Measured | Status |
|---|---|---|
| Where a 12K prompt's time goes (unitrace, device time) | device busy 14.6 of 26 s: dense kernels 6.5 s (graphs 11.4 s of wall), MoE 3.65 s (6.5 s of wall), host-to-device copies 4.05 s (~43 GB, every expert not in VRAM, once per prefill call), the rest host work (PLE gather, warm-up) | -- |
| The host-device link | PCIe 3.0 x16 (8 GT/s: the Ryzen 7 5700 is a Cezanne part): ~12.5 GB/s for every copy, the expert uploads included | hardware |
| Expert uploads on a side queue | exact; the GPU slows the dense graphs by about the copies' time: 12K 26.1 -> 25.0 s, 48K 81.1 -> 79.0 s, benchmark unchanged | rejected (`dropped-features.md`) |
| `--batch 49152`: a 48K prompt in one prefill call (one expert sweep instead of three) | 48K synthetic 81.8 -> 75.6 s (123.6 -> 43.9 GB read; the prefill borrows 11.7 GB of the expert tier instead of 7.0); benchmark unchanged (its long prompts are under 16K: prefill 220.8 s against 222.0) | **adopted (launcher)**: 98K prompt at 131K context 164.2 -> 153.2 s (236.9 -> 85.2 GB read), no device OOM |
| The benchmark's prefill by path | the batched prompt path (`eval_batch`, follow-up turns) 136 s of 220: expert uploads 40.9 s (one blocking copy an expert part, every RAM-resident expert a chunk touches, PCIe 3.0), reads 30.9 s, MoE graphs 38 s, layers 13 s; the long-prompt path ~85 s. CPU instead of an upload pays only for experts a batch touches about three times or fewer (~176 us an upload against 45-60 us a token): small batches only | next: how the reference engine handles these prompts |
| The batched path's CPU share (the reference engine's prompt CPU share): RAM-resident experts few tokens route to computed on the CPU beside the GPU, chosen so both sides end together | first version (a thread per layer, fixed costs): the CPU spent 45 s to save 24 s of uploads, and decode (19.0 -> 20.2 ms/token) and the 48K prompt (71 -> 80 s) slowed after it (OpenMP teams built per thread). Second (one persistent worker, both costs measured as running means), same window off / on: benchmark prefill 213.3 -> **191.7 s**, wall 497 -> 457 s, decode 19.7 / 19.2 ms/token, the batched path's uploads 43.2 -> 14.3 s (CPU 39.6 s beside them), agent TTFT 35.4 -> 30.8 s, t4 3.25 -> 1.82 s, t5 2.01 -> 1.33 s, every answer correct. Replay NLL after a 400-token prompt with warm tiers 0.5293 (off) vs 0.4970 / 0.4753 (on): no worse, but not repeatable (the split moves with timing; `FTI_CB_CPU_ADAPT=0` fixes it) | **adopted (default on)** |
| The defaults after the night (batched path pipelined + CPU share, early read-ahead, `--batch 49152`), launcher only | reference hash 06d1598c2189526f unchanged; benchmark **449 s** (reference engine 431.8 s), prefill 191.9 s, decode 19.0 ms/token, every answer correct; agent TTFT 30.9 s (27.1), t4 1.84 s (1.24), t5 1.36 s (1.22), t1 5.82 s (2.60), 48K 71.9 s (55.4) | -- |
| Prompts up to 2048 tokens on the batched path (`prefill_decode_max` 512 -> 2048) | same window: t1 (595 tokens, fresh) 5.68 -> 3.02 s; the agent turns' first turns take the batched path either way (their difference between the two runs was the run's state) | **adopted (engine default)** |
| The batched path's VRAM-resident graph run after the first misses' reads are submitted and the CPU share started (it ran first) | exact with the share off (400-token hash 5d5afcc9ec4ecd65 again); benchmark (defaults) **446 s** (reference engine 431.8), prefill 176.0 s, decode 20.0 ms/token, agent TTFT **26.9 s** (27.1), t5 1.21 s (1.22), t4 1.89 s (1.24), t1 3.05 s (2.60), t2 3.02 s (2.75), 48K 71.0 s (55.4); every answer correct. (A run before it at 553 s / 23.2 ms per token was interference on the box: GPU layer time 13.0 against 11.2 ms) | **adopted** |
| Where the 48K prompt's prefill goes in the server (kernels compiled) | 68.7 s: dense graphs 37.4 s, MoE 25.8 s, blocking reads 1.7 s; the reference engine's 48K: dense work ~17 s, MoE ~19 s + 12.8 s waiting for copies. The expert streaming is no longer the long prompt's limit: its dense kernels are | next: dense prefill kernels |
| ggml patches 50 + 51: the grouped dequant-GEMM takes the engine's SOA weight types (Q2_0_SOA, IQ4_NL_SOA, Q8_0_SOA = the base formats in the reorder layout; patch 50 adds the Q2_0 reorder-layout A stage). The VRAM tier keeps the down projections in these types, so a prompt's MUL_MAT_ID over them ran the per-expert loop (dequantize + activation convert + library GEMM per active expert, ~8,000 launches at 115 tokens) | same window, pre / post: benchmark **493 -> 426 s** (reference engine 431.8), prefill 184.0 -> 164.9 s, batched-path MoE graphs 47.4 -> 24.0 s, agent TTFT 29.5 -> **24.9 s** (27.1), t4 3.65 -> 1.50 s, t5 1.76 -> 1.13 s (1.22), t1 2.80 -> 2.57 s (2.60); all answers correct; replay NLL after a 400-token prompt 0.5043 -> 0.4933 (both runs of each) | **adopted** (patch 50 alone changed nothing: the tier's Q2_0 is a separate type, not reordered Q2_0) |
| Batched path: read the NEXT layer's experts that neither tier holds while this layer runs (all of them, from the layer's start) | 8.75 GB read ahead for a 400-token prompt against the 2.2 GB the path misses: routing is skewed and the tiers hold the popular experts, so a layer's 60-136 non-resident experts are the rarely-routed tail (~20 used at 400 tokens). Benchmark same window: prompt-batch read waits 19.3 -> 27.2 s, 500-600-token prompts +1.2 s, agent TTFT 26.8 -> 33.4 s | rejected (replaced by the predicted read below) |
| `FTI_CB_AHEAD` (default on): the layer graph predicts the next layer's experts (router of L+1 on L's residual, top 12 per token); the predicted ones neither tier holds are read on the prefill reader thread into the second host staging once L's own misses have landed | 400 tokens: 1,414 read, 1,057 used (75%), the cache's own miss reads 3,699 -> 543; replay NLL 0.4992 -> 0.4999 (chunk order, not bytes). Benchmark same window off / on: prefill 180.1 -> 167.3 s, prompt-batch read waits 22.5 -> 16.4 s, t1 3.36 -> **2.26 s** (reference engine 2.60), t2 3.07 -> **2.37 s** (2.75), all answers correct. Reader ~0.7 ms per expert (~2.5 GB/s); 32 io workers instead of 16: 0.66-0.74 ms, waits 0.15 -> 0.1 s at 400 tokens, 12K streamed 25.6 -> 25.0 s: not changed | **adopted** |
| `FTI_CB_AHEAD` reads started right after the layer's routing (beside its few unpredicted misses) instead of after its own reads | same window: prompt-batch read waits 15.7 -> 8.7 s, prefill 167.7 -> 161.4 s, agent first turns 21.6 -> 18.2 s (reference engine 14.8), agent TTFT 27.5 -> **23.2 s** (27.1), t2 3.36 -> 2.35 s, benchmark 457 -> **431 s** (431.8). Misses in that run: a1 answered "about 32°F" (the grader wants "32.4"), know2 item 17 "U Thant" (5 of 84 past runs answer that) | **adopted** |
| Long prompts: hyper-connection down + inject as one matmul (weights declared as views of one [10240, 324] tensor; prompts over 16 rows) | the residual's BF16 conversion once instead of twice per mixer: 12K dense graphs 11.54 -> 11.35 s (both orders), replay NLL 0.4987 -> 0.4991 (numerics). Aliasing the weights where the loader happened to place them adjacently found 6 of 96 | **adopted** (small) |
| 48K attention: gathered sparse kernel (patch 25) vs dense FLASH_ATTN | dense attention ~8.5 s of the 48K prefill (oneDNN micro_sdpa ~40 TFLOPS); each query uses 2,052 cells (513 indexer blocks of 4). Adjacent queries share little: the union of 4 / 8 / 16 / 64 queries is 2.44 / 3.67 / 5.21 / 8.23x one query's cells at n_kv 22K, so a block-sparse tile (8 queries) gathers ~2.2x less but computes ~2.7x more. GGML_SYCL_SPF_MIN_KV 45056 -> 32768: attention 17.87 -> 17.36 s (fti-gen 48K) | open: see the reference engine's QSA prefill before a rewrite |
| The batched path borrowed the first prefill staging as its bounce without untagging it: a streamed prefill's wrap-around read of layer 0 could stay tagged as staged after a short prompt overwrote it, and the next long prompt's layer 0 MoE would compute on the bounce's bytes | `borrow_scratch()`: waits out a read landing there, cancels a queued one, forgets the layer | **fixed** |
| Kernel compilation | `unitrace -h` of a fresh 12K prefill: `zeModuleCreate` 7.9 s of 27 s (64 modules, up to 2.5 s each): every fresh process compiles its GPU kernels on first use, so the fti-gen prefill times above carry ~8 s of it (A/B comparisons unaffected); the driver's cache (`~/.cache/neo_compiler_cache`) is at 883 MB of its 1 GB default | -- |
| The SYCL runtime's persistent device-code cache (`SYCL_CACHE_PERSISTENT=1`) | the process segfaults at its first prefill, with the old cache directory and with a fresh one (`SYCL_CACHE_DIR`); nothing is written | rejected; ahead-of-time device code (`spir64_gen`) left to try |
| Long-prompt path: the next layer's read queued at the start of each layer, behind the current one (`prefetch_layer(.., keep)`; it used to be queued only after the current layer's upload, so the disk waited through every upload) | exact (prefill hashes identical); blocking reads at 12K 3.95 -> 0.3 s, 12K 26.05 -> 24.8 s, 48K unchanged (81.1 s); benchmark t1 (595 tokens) 6.51 -> 5.75 s | **adopted** |
| ... and each layer's experts read and uploaded in groups as they land (`FTI_PF_GROUPS`) | exact; nothing over the read-ahead alone (12K 25.6 vs 24.8 s, 48K and the benchmark equal) | rejected (`dropped-features.md`) |
| Batched prompt path (<= 512 tokens) pipelined: the next chunk's expert reads submitted before this chunk uploads and computes (`fetch_batch_begin` / `_end`, the bounce in two halves; `FTI_CB_NO_PIPE=1` off) | exact (decode hash after a 400-token prompt identical); benchmark: the batched path's reads 32.3 -> 18.1 s, prefill 218.7 -> 202.8 s, agent turns' time to first token 37.1 -> 33.4 s (reference engine 27.1), t2 (502 tokens) 3.98 -> 3.58 s, t5 (98) 2.15 -> 1.51 s | **adopted** |
| Three drafts with the arena and the 3-4 position fusions (cost 0.3 / 0.25) | essay / code / code-t07 47.2 / 49.3 / 47.7 and 46.8 / 50.3 / 46.6 tok/s against 50.6 / 52.4 / 49.9 with two: the third draft's acceptance does not pay its position | rejected: two drafts |
| The CPU experts (misses served from the RAM tier): a CPU-only micro-benchmark of the engine's pass (gate + up MUL_MAT_ID, SwiGLU, down, one copy an expert) on the Ryzen 7 5700 (8 cores, AVX2) | per-call setup 5-12 us (not the cost); per expert-token at 8 threads 41-46 us (IQ2_XS / Q2_0) and ~60 us (IQ3_S / IQ4_NL) with the weights warm in L3, 94 / 132 us for one cold expert at one position (DRAM latency), compute-bound from two positions on. `KMP_BLOCKTIME` 1 ms already hides the thread wake-up between layers (0: 243 us, 5 or 50: no better). The engine's ~164 us an expert adds its separate reduce graph and host work: ~1% of decode left | at the CPU kernels' floor |
| Experts shared by neighbouring tokens (decode routing dump, 384 tokens, layers 1-47) | 2.85 of 10 for tokens t and t+1 (1.5-5 by layer; 1.48 for distant tokens, ~0.2 if random); distinct experts in K consecutive tokens 17.1 / 23.3 / 28.7 for K = 2 / 3 / 4, i.e. 86 / 78 / 72% of the per-position reads. A MoE kernel grouping a verify step's positions by expert would read at most 14-28% fewer expert bytes (~1 ms at two positions, ~2.5 at three), less what L2 already serves (the measured MoE cost is 1.83x / 2.68x of one position) | not built: six fused kernels to rewrite for ~2-4% |
