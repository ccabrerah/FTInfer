#!/bin/bash
# fti-server with the B70 configuration (docs/B70-config.md). Extra arguments are appended, so a supervisor
# can add --host/--port (the server takes the last value of a repeated flag) or --mmproj.
#   FTI_B70_LLAMA=~/src/llama-b70 FTI_B70_GSQ=~/models/.../gsq-rco FTI_B70_HEAD=<overlay head> scripts/b70/fti-b70.sh
# exec, deliberately: a supervisor that treats this process exiting as "VRAM released" must see fti-server
# itself, not a wrapper that could outlive it. FTI_LOCK_HOST needs the memlock limit raised
# (LimitMEMLOCK=infinity under systemd); check the log for "locked (VmLck".
# Every switch below is a default: a value the caller already exported wins (an A/B can turn one off).
# --batch 49152: a long prompt is streamed in 48K-token calls, each one sweep of the experts over PCIe (48K prompt -7.7%,
# 96K -6.7%; the prefill borrows up to 11.7 GB of the expert tier instead of 7, returned after the prompt).
set -e
HERE=$(cd "$(dirname "$0")/../.." && pwd)
LLAMA=${FTI_B70_LLAMA:-$HOME/src/llama-b70}
GSQ=${FTI_B70_GSQ:?set FTI_B70_GSQ to the directory with the GSQ-RCO Q2_0 shards}
STOCK=$GSQ/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
HEAD=${FTI_B70_HEAD:-$STOCK}                 # an overlay head (scripts/b70/build-overlay.sh), or the stock model
set +u; source ${ONEAPI:-/opt/intel/oneapi/setvars.sh} --force >/dev/null 2>&1; set -u
export FTI_GGML_BACKENDS=$LLAMA/build-sycl/bin FTI_REQUIRE_GPU=${FTI_REQUIRE_GPU:-1} FTI_VOCAB_MODEL=$STOCK
export ONEAPI_DEVICE_SELECTOR=${ONEAPI_DEVICE_SELECTOR:-level_zero:0} UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=${UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS:-1} SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=${SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS:-1}
export NEOReadDebugKeys=${NEOReadDebugKeys:-1} EnableSharedSystemUsmSupport=${EnableSharedSystemUsmSupport:-0}                # shared-system USM off in the compute runtime (measured at no cost)
# Exclusive expert tiers: RAM holds what VRAM does not, a promotion reads its VRAM victim back into RAM. Without it the RAM
# tier mirrors VRAM residents and most of it is wasted (expert I/O 14.4 -> 2.4 ms/step when adopted). It used to be exported
# by the deployment, not here, so a start through this launcher alone ran inclusive. FTI_RAM_EXCLUSIVE=0 turns it off.
if [ "${FTI_RAM_EXCLUSIVE:-1}" = 0 ]; then unset FTI_RAM_EXCLUSIVE; else export FTI_RAM_EXCLUSIVE=1; fi
export GGML_SYCL_FA_ONEDNN=${GGML_SYCL_FA_ONEDNN:-1} GGML_SYCL_ENABLE_MKL_FA=${GGML_SYCL_ENABLE_MKL_FA:-0}          # oneDNN flash attention
export FTI_DEV_MASK=${FTI_DEV_MASK:-1} FTI_QSA_PACK=${FTI_QSA_PACK:-1} FTI_LOCK_HOST=${FTI_LOCK_HOST:-1}          # prefill inputs on the device; locked host memory
export GGML_SYCL_FUSE_IDX=${GGML_SYCL_FUSE_IDX:-1}                                      # prefill: the sparse-attention indexer's head sum as one kernel (patch 16)
export GGML_SYCL_FUSE_HC=${GGML_SYCL_FUSE_HC:-1} GGML_SYCL_FUSE_HC_DECODE=${GGML_SYCL_FUSE_HC_DECODE:-1}            # hyper-connection combine+norm fusion
export KMP_BLOCKTIME=${KMP_BLOCKTIME:-1} GGML_SYCL_MMVW=${GGML_SYCL_MMVW:-1} GGML_SYCL_SMALLK=${GGML_SYCL_SMALLK:-1} GGML_SYCL_MOE_Q2W=${GGML_SYCL_MOE_Q2W:-1} FTI_PREDICT_CUR2=${FTI_PREDICT_CUR2:-1}   # decode
export FTI_Q2_SOA=${FTI_Q2_SOA:-1} GGML_SYCL_FUSE_SPARSE_DECODE=${GGML_SYCL_FUSE_SPARSE_DECODE:-1} GGML_SYCL_FUSE_HC_GATE=${GGML_SYCL_FUSE_HC_GATE:-1}                         # decode (patches 09-11)
export FTI_IQ4_SOA=${FTI_IQ4_SOA:-1}                                                                                # iq4_nl experts in VRAM as IQ4_NL_SOA (patch 17)
export GGML_SYCL_Q8W=${GGML_SYCL_Q8W:-1} GGML_SYCL_Q8W_NCOLS=${GGML_SYCL_Q8W_NCOLS:-1}                                                        # 2-4-column Q8_0 matvecs (the MTP verify step) on patch 18's wide kernel (patch 28); one token stays on llama.cpp's exact ESIMD kernel
export GGML_SYCL_DMMV_NCOLS=${GGML_SYCL_DMMV_NCOLS:-1}                                                                        # 2-4-column Q5_K/Q6_K matvecs through the ESIMD kernel (patch 24; the MTP verify step)
export FTI_LEND_RESTORE=${FTI_LEND_RESTORE:-1}                                                                           # after a streamed prompt, read the lent layers' VRAM experts back before decode
export FTI_LEND_FIT=${FTI_LEND_FIT:-1}                                                                               # a streamed prompt lends only what it needs, per layer: agent turns -1.2 s, replies after them faster
export FTI_MTP_SHARED_CELLS=${FTI_MTP_SHARED_CELLS:-1}                                                                       # the draft head attends over the trunk's selected cells (last attention layer), not its whole cache
export FTI_PF_VRAM=${FTI_PF_VRAM:-1}                                                                                # a streamed prefill copies VRAM-resident experts on the device instead of reading them (needs patch 30)
export FTI_Q8_SOA=${FTI_Q8_SOA:-1}                                                                                 # q8_0 experts in VRAM as Q8_0_SOA, their own one-token MoE matvec (patch 31)
export FTI_PROMOTE_D2D=${FTI_PROMOTE_D2D:-1}                                                         # a promotion's victim staged on device, its read-back on a side queue (patches 33+35): settle ~2.8 -> ~1.7 ms/token, placement identical
export FTI_HC_PRE_OP=${FTI_HC_PRE_OP:-1} FTI_LIGHTNING_IDX=${FTI_LIGHTNING_IDX:-1}                                                      # llama.cpp's DSV4_HC_PRE for the mixer's gate + stream mean (all steps; patch 14's mean fusion is gone) and its LIGHTNING_INDEXER at decode / verify steps
export FTI_UPLOAD_SKIP=${FTI_UPLOAD_SKIP:-1} FTI_DOWN_FOLD=${FTI_DOWN_FOLD:-1} FTI_GRAPH_STASH=${FTI_GRAPH_STASH:-1} FTI_LATE_NARROW=${FTI_LATE_NARROW:-1} FTI_PACK_MULTI=${FTI_PACK_MULTI:-1}   # decode: skip zero uploads, fold the HC down scale, keep per-T layer graphs, late fold sized to the promotion budget, readback pack at verify steps (all ours, opt-in)
export GGML_SYCL_MMID_SMALL_T=${GGML_SYCL_MMID_SMALL_T:-1} GGML_SYCL_TOPK_DIV_OUT=${GGML_SYCL_TOPK_DIV_OUT:-1}   # patches 01, 12: MUL_MAT_ID of <= 8 tokens per token on the fused kernel, router top-k writing the DIV
export FTI_WARM_COUNTS="${FTI_WARM_COUNTS:-$HOME/.cache/ftinfer/expert-counts-$(basename "$HEAD" .gguf).bin}"   # warm start: per-expert use counts persist here; the next start fills the tiers with the hot experts before the first request (~9 s)
mkdir -p "$(dirname "$FTI_WARM_COUNTS")" 2>/dev/null || { echo "fti-b70.sh: cannot create $(dirname "$FTI_WARM_COUNTS"): warm start off" >&2; unset FTI_WARM_COUNTS; }
export GGML_SYCL_IQ4_SOA_LPR=${GGML_SYCL_IQ4_SOA_LPR:-8} GGML_SYCL_Q2_LPR=${GGML_SYCL_Q2_LPR:-8}                                                    # 8 lanes per expert row: no idle lane on 20-/40-block rows (patches 17, 32)
export GGML_SYCL_FUSE_SPARSE_PREFILL=${GGML_SYCL_FUSE_SPARSE_PREFILL:-1} GGML_SYCL_SPF_MIN_KV=${GGML_SYCL_SPF_MIN_KV:-45056}                                    # long prompts: QSA attention gathered per query on DPAS past n_kv 45K (patch 25)
export GGML_SYCL_DNNL_DETERMINISTIC=${GGML_SYCL_DNNL_DETERMINISTIC:-1} GGML_SYCL_TOPK_DETERMINISTIC=${GGML_SYCL_TOPK_DETERMINISTIC:-1}                                 # bit-identical runs: oneDNN matmuls and the radix top-k without atomics (patches 26-27)
export GGML_SYCL_TOPK_WG=${GGML_SYCL_TOPK_WG:-1} GGML_SYCL_FUSE_HC_MIX=${GGML_SYCL_FUSE_HC_MIX:-1} GGML_SYCL_FUSE_ADDCHAIN=${GGML_SYCL_FUSE_ADDCHAIN:-1} GGML_SYCL_FUSE_MOESUM=${GGML_SYCL_FUSE_MOESUM:-1} GGML_SYCL_FUSE_CONV=${GGML_SYCL_FUSE_CONV:-1}   # decode fusions (patches 12-15)
export GGML_SYCL_FUSE_SCALE_SILU=${GGML_SYCL_FUSE_SCALE_SILU:-1} GGML_SYCL_FUSE_GATE_BCAST=${GGML_SYCL_FUSE_GATE_BCAST:-1} GGML_SYCL_FUSE_ROUTE_GATHER=${GGML_SYCL_FUSE_ROUTE_GATHER:-1} GGML_SYCL_FUSE_PREDICT=${GGML_SYCL_FUSE_PREDICT:-1} GGML_SYCL_FUSE_ADDCHAIN_VIEWS=${GGML_SYCL_FUSE_ADDCHAIN_VIEWS:-1}   # decode glue as merged kernels (patch 37, bit-identical): layer graphs -3%
export GGML_SYCL_FUSE_CONV_T=${GGML_SYCL_FUSE_CONV_T:-1} GGML_SYCL_FUSE_POOL=${GGML_SYCL_FUSE_POOL:-1} GGML_SYCL_FUSE_MASK=${GGML_SYCL_FUSE_MASK:-1}                                     # decode glue, round 2 (patch 38, bit-identical): layer graphs -2.3%
export GGML_SYCL_FUSE_MULTI_MMV=${GGML_SYCL_FUSE_MULTI_MMV:-1} FTI_MMV_ADJACENT=${FTI_MMV_ADJACENT:-1}                                              # a verify step's q8_0 projections of one input as one launch (patch 39 + the engine's node order, bit-identical): layer graphs -1.3%
export GGML_SYCL_MMID_SOA_T=${GGML_SYCL_MMID_SOA_T:-1} GGML_SYCL_FUSE_MULTI_MMV_GLU=${GGML_SYCL_FUSE_MULTI_MMV_GLU:-1} GGML_SYCL_LIDX_DECODE=${GGML_SYCL_LIDX_DECODE:-1} GGML_SYCL_TOPK_SCAN=${GGML_SYCL_TOPK_SCAN:-1} GGML_SYCL_FUSE_MOESUM_W=${GGML_SYCL_FUSE_MOESUM_W:-1} GGML_SYCL_FUSE_PACK_IDS=${GGML_SYCL_FUSE_PACK_IDS:-1}   # decode round 4 (patch 40, bit-identical): short -1.3%, 52K context -2.1%
export GGML_SYCL_MOE_IQ_GLU=${GGML_SYCL_MOE_IQ_GLU:-1}                                                                       # i-quant expert gate + up + swiglu as one kernel (patch 43, bit-identical at one token): layer graphs -5% on an IQ2/IQ3 gate/up model
export GGML_SYCL_MMID_SCHED=${GGML_SYCL_MMID_SCHED:-3}                                                # long prompts: the grouped dequant-GEMM also for wide expert slices (> 64 rows; upstream's per-expert GEMM loop otherwise): 12K prefill MoE -14%
# The MTP draft head (docs/B70-config.md, "MTP"): FTI_B70_MTP = the head (its experts in Q2_0, all on the device),
# FTI_B70_DRAFT_VOCAB = the token ids it may draft (optional). Up to two drafts a step (the server's cost model picks
# one or two), no layer-0 prefetch pass, and the expert tier one GB smaller for the head.
MTP=()
if [ -n "${FTI_B70_MTP:-}" ]; then
  export FTI_MTP_EXPERTS_VRAM=1 FTI_NO_SPEC_L0=1
  [ -n "${FTI_B70_DRAFT_VOCAB:-}" ] && export FTI_MTP_DRAFT_VOCAB=$FTI_B70_DRAFT_VOCAB
  MTP=(--vram 24 --mtp "$FTI_B70_MTP" --mtp-drafts 2)
fi
exec "$HERE/build/fti-server" "$HEAD" \
    --ctx 131072 --kv q8_0 --vram 25 --ram 13 --batch 49152 --prefill-chunk 6144 --reserve 2048 --prefix-cache 3 \
    "${MTP[@]}" "$@"
