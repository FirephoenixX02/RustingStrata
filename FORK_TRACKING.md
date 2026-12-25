# Fork Tracking - RustingStrata MI50 (Vulkan) Optimizations

> Tracks the MI50 / Radeon Pro VII (gfx906, Vega 20) Vulkan optimization fork of RustingStrata.
> The optimizations are ported/adapted from the donor fork `../llama.cpp-MI50` (`gfx906/mi50-optimization`), where they
> were developed for CUDA/HIP and GCN/Vulkan-relevant kernel patterns.

## Snapshot

| Field | Value |
|-------|-------|
| **Fork repo** | `https://github.com/FirephoenixX02/RustingStrata` (working tree README) |
| **Upstream** | `https://github.com/RustingStudio/RustingStrata` |
| **Base / merge-base** | `29d5097c` (`Reuse GPU prompt prefixes and report failed loads, memory errors and disabled drafts`) |
| **Current local `main`** | `baab6641` (`vulkan: stage DeltaNet K/Q/V blocks in shared memory`) |
| **Published `origin/main`** | `11bacfe0` (first 13 Vulkan optimizations) |
| **Commits ahead of base** | 18 |
| **Last update** | 2026-12-26 |
| **Target device** | AMD Radeon Pro VII / MI50 (gfx906, RADV Vega20), Vulkan |
| **Validation model** | Qwen4-35B-A3B Uncensored AD-Q4_K_M on Vulkan, greedy bench with MTP |

## Summary

All committed changes are Vulkan kernel or dispatch-path optimizations aimed at gfx906 / MI50-class GPUs, which are
wave64 and do not have cooperative-matrix support. They cover quantized GEMV/GEMM decode paths, dispatch fusion for
Qwen4exp hyper-connections and Gated DeltaNet, fewer/cheaper launches, and prefill attention tile improvements.

The fork currently has **18 commits ahead of base**, all validated against the relevant kernel tests and Qwen4-35B-A3B
Q4_K_M bench runs. MTP draft acceptance remained **384/384** across the bench runs.

## Commit Inventory (oldest -> newest)

| # | Commit | Title | Reason / effect | Validation |
|---|--------|-------|-----------------|------------|
| 1 | `56bc8d92` | `vulkan: port remaining quant decode and paired GEMM paths` | Extend warp-cooperative GEMV decode to Q4_1/Q5_1 and IQ4_NL/IQ4_XS, extend paired `qw2` GEMM weight loads to remaining quant types, fix MXFP4 half selection and Q2_0 pair expansion. | `vulkan_type_matrix` (33/33 types), `gemv_partial_superblocks_and_q2_0`, `int8_gemm_dense_matches_reference` |
| 2 | `2ed5b3bf` | `vulkan: skip padded rows in partial MoE gemmi tiles` | Skip dot products for rows past the tile's valid position count in partial MoE `gemmi` tiles; keeps valid outputs' summation order. | `vulkan_type_matrix`; new `partial_moe_gemm_tiles_match_dense` for cnt 1..26 across Q4_K/Q6_K/Q8_0/Q2_K/MXFP4; pp512 331.8 tok/s |
| 3 | `038430f5` | `vulkan: port paired swiglu quantization (swiglu_q2)` | Run routed and shared expert SwiGLU quantization in one launch, matching two `swiglu_q` dispatches bit for bit; saves a launch on the MoE shared-expert path. | `swiglu_q2_matches_two_swiglu_q` bit-identical; Qwen4 bench MTP 384/384, pp512 335.5 tok/s, pp4096 784.1 tok/s |
| 4 | `414149b5` | `vulkan: coalesced GEMV decode for Q2_0 and IQ2/IQ3 types` | Warp-cooperative super-block decode for Q2_0, IQ2_XS, IQ2_S, IQ3_S: one coalesced word per lane plus shuffles instead of repeated unaligned loads. | `vulkan_type_matrix` (33/33), `gemv_partial_superblocks_and_q2_0` |
| 5 | `b513b6a3` | `vulkan: fuse hc_silu into paired GEMV (gemvq2_silu)` | Add output transform to `gemv_q` so the first matrix of a quantized `gemvq2` pair writes `silu(y * sc)` directly; saves a dispatch per hyper-connection read. | `gemvq2_silu_matches_gemvq2_then_hc_silu` bit-identical over 12 Q4_K cases; bench MTP 384/384 |
| 6 | `fcc773ef` | `vulkan: fuse hyper-connection write and stream norms` | Single-launch `rms_norm_streams` and `hc_write_norm` for qwen4exp hyper-connections, replacing per-stream norm launches and a separate `hc_write`. | `hc_fused_kernels_match_unfused_bits` bit-identical; bench MTP 384/384, pp4096 788.0 tok/s, tg128 65.9/63.3 tok/s |
| 7 | `121aa8e9` | `vulkan: paired GEMM decode for remaining IQ1/IQ3 types` | Add paired 16-weight decode (`qw2`) for IQ1_S, IQ1_M, IQ3_XXS, sharing block scale/sign/aux fields and contiguous grid loads. | `vulkan_type_matrix` (33/33), including `gemm_dense` for Q4_K/Q6_K/Q8_0/Q2_K/MXFP4 and all IQ types |
| 8 | `725a374c` | `vulkan: fuse hc_mix with its quantized copy (hc_mix_q)` | Fuse plain qwen4exp `hc_mix` and `quant_xq` of the mixed rows into one dispatch. | `hc_fused_kernels_match_unfused_bits` bit-identical; bench MTP 384/384, pp4096 788.0 tok/s |
| 9 | `ff2df503` | `vulkan: fuse conv_seq state update and snapshots` | Run the chunked GDN causal convolution and state/snapshot update in one workgroup dispatch, owning 32 channels and parallelizing over tokens. | `conv_seq_matches_steps` bit-identical at T=2 and T=10 including snapshots; bench MTP 384/384 |
| 10 | `ad69e59c` | `vulkan: streamline prefill attention mask and online softmax` | Hoist/cache QSA mask words per key tile in `attn_prefill_tile` and reload only on 128-key word changes in `attn_prefill_dp`; skip zero-mask tiles. In the one-key online softmax evaluate only the non-equal exponent branch, preserving updates. | All `attn_prefill` tests; bench MTP 384/384, pp512 339.6 tok/s, pp4096 830.1 tok/s |
| 11 | `8254e517` | `vulkan: fast-path f16 prefill attention tiles` | Load f16 KV tiles directly as halves and skip per-key mask/window/causal checks when a tile is fully visible with all-ones mask; arithmetic/order unchanged. | All `attn_prefill` tests; bench MTP 384/384, pp512 341.5 tok/s, pp4096 817.5 tok/s |
| 12 | `06511878` | `vulkan: chunked float GEMV path for few-row GEMMs` | Route dense float GEMMs with `rows <= 16`, `cols >= 2048` through `gemv_f` in chunks of up to 16 columns to fill the GPU; larger row counts stay on the GEMM path because extending to 256-row routers regressed pp4096 (815 -> 596 tok/s). | New `few_row_float_gemm_matches_reference` over 1x2048x33, 4x2560x17, 16x4096x16; bench MTP 384/384 |
| 13 | `11bacfe0` | `vulkan: use DeltaNet in-kernel gates in prefill` | Pass `dt_bias` and `a` to `deltanet` on single-slot prefill and skip `ssm_gates`; the shader already applies the gate transform once per warp per token with the same bits. Rows mode keeps `ssm_gates`. | `deltanet_chunk_matches_steps`, `deltanet_gates_match_ssm_gates`; bench MTP 384/384 |
| 14 | `dbf91ed2` | `vulkan: fuse hc up GEMV with hc_mix_q (hc_up_mix_q8_0)` | Port Q8_0 hyper-connection read fusion: workgroup quantizes low-rank input, computes 32 mixed rows per stream with `gemv_q`'s Q8_0 lane math into shared memory, then mixes/quantizes 32 values as `hc_mix_q` does. Saves separate GEMV and `quant_xq` dispatches on decode. | `hc_up_mix_q_matches_gemv_then_hc_mix_q` bit-identical for 1/3 tokens with non-unit scale; `hc_fused_kernels_match_unfused_bits`; bench MTP 384/384, pp512 341.8 tok/s, pp4096 785.9 tok/s, tg128 66.1/62.7 tok/s |
| 15 | `f065c58d` | `vulkan: fuse hyper-connection norm quantization into its launch` | Add optional `quant_xq` output to `rms_norm_streams` and `hc_write_norm`; report `hc_norm_xq` when stream width is a multiple of 32 so hyper-connection reads no longer launch a separate `quant_xq` before down/inject GEMV. | `hc_fused_kernels_match_unfused_bits` bit-identical for both kernels (`clear` false/true); bench MTP 384/384, pp512 345.5 tok/s, pp4096 784.9 tok/s |
| 16 | `50cecd2c` | `vulkan: fuse norm q8 prefill layout and reuse it for hyper-connection GEMMs` | Extend `rms_norm_streams` with `quant_q8` layout and expose `rms_norm_streams_q8`: one launch computes per-stream norms and writes cached q8 rows. Use it for HIP/Vulkan hyper-connection prefill, mark cache key, and pass `SAME_X` to both `down` and `inject` GEMMs so x is quantized once instead of twice. Also pass the llama-numerics specialization constant to fused quant kernels (`rms_norm_streams`, `hc_write_norm`, `hc_mix_q`). | New `rms_norm_streams_q8_matches_unfused_prefill_gemm` bit-identical for norm output and two `SAME_X` Q8_0 GEMMs; `hc_fused_kernels_match_unfused_bits`; bench MTP 384/384, pp512 347.1 tok/s, pp4096 792.6 tok/s, tg128 65.7/62.2 tok/s |
| 17 | `5b7b0907` | `vulkan: transpose prefill attention K/V tiles to half2 words per lane` | Store shared K/V tile as `[key][j/2][lane]` half2 words so each key dot reads `WPL` conflict-free 32-bit shared words instead of `PER` scalar f16 loads; unpack two values per word. Values keep `tq_idx` order and dot/accumulation order is unchanged. | All `attn_prefill` tests (64/128/256 head dims, QSA mask/tile skip, sink/window, q8 repeatability); bench MTP 384/384, pp512 347.0 tok/s, pp4096 805.8 tok/s (792.6 before), tg128 65.7/62.2 tok/s |
| 18 | `baab6641` | `vulkan: stage DeltaNet K/Q/V blocks in shared memory` | Port `deltanet_seq` block staging to Vulkan: each workgroup loads a block of up to C tokens of the shared K/Q head and its V rows into shared memory once, instead of every state-row lane reloading K/Q from global memory for every token. Inactive row warps still join staging for uniform barriers; state/output writes are guarded. Arithmetic/token order unchanged. | `deltanet_chunk_matches_steps` bit-identical chunk vs steps for both `ilv` modes (out/state/snapshots 0.00e0), `deltanet_gates_match_ssm_gates`; profile DeltaNet 1273 -> 674 ms; bench MTP 384/384, pp512 353.0 tok/s, pp4096 837.5 tok/s (805.8 before), tg128 66.4/62.7 tok/s |

## Current Benchmark Snapshot

Qwen4-35B-A3B Uncensored AD-Q4_K_M, Vulkan/RADV on Radeon Pro VII, `bench --gpu`, greedy with MTP:

| Stage | pp512 (tok/s) | pp4096 (tok/s) | tg128 short/long (tok/s) | MTP acceptance |
|---|---:|---:|---:|---:|
| Before this port round (reference) | ~314.7 | ~745.2 | ~35.3 / — | — |
| After commit 14 (`dbf91ed2`) | 341.8 | 785.9 | 66.1 / 62.7 | 384/384 |
| After commit 15 (`f065c58d`) | 345.5 | 784.9 | 65.7 / 62.3 | 384/384 |
| After commit 16 (`50cecd2c`) | 347.1 | 792.6 | 65.7 / 62.2 | 384/384 |
| After commit 17 (`5b7b0907`) | 347.0 | 805.8 | 65.7 / 62.2 | 384/384 |
| After commit 18 (`baab6641`) | 353.0 | 837.5 | 66.4 / 62.7 | 384/384 |

The reference row is the older pre-fusion profile/bench snapshot; expert placement and CPU/GPU scheduling still cause some
run-to-run variance. All optimization commits kept MTP acceptance at 384/384.

## Deferred / Not Ported

### `qsa_select` parallel radix-select bin search — NOT ported

The MI50 top-k radix-select parallel bin search was attempted in `qsa_select.comp` (replacing the serial 256-bin scan
with a suffix scan over the histogram). The attempt was **not committed and has been reverted completely**:
`src/vulkan/shaders/qsa_select.comp` and `src/vulkan/spv/qsa_select.spv` are back at their previous committed versions.

Reason: the kernel caused a Vulkan driver hard crash (`radv: GPUVM fault detected`, lost logical device/context) during
the QSA tests. Do **not** port or re-try this optimization unless it is redesigned and validated from scratch.

### Other MI50 items not yet ported

These larger/riskier MI50 changes remain open and are not part of the current fork commits:

- Vulkan weight repack/planar layouts, including MXFP4 repack and Q2_0/Q2_K plane work.
- Full register-blocked / dedicated F32 GEMM path (the existing chunked few-row `gemv_f` path is committed).
- Full software-pipelined attention (prefill attention currently has mask/softmax fast paths and transposed half2 tiles).
- Vectorized RMSNorm with exact summation-order preservation.
- Radix top-k / topk_rows redesign (see the explicitly rejected `qsa_select` attempt above).
- MoE route caching / additional multi-matrix sibling matvec grouping.

## Validation Commands Used

Representative targeted kernel tests:

```bash
STRATA_TEST_BACKENDS=vulkan cargo test --release --offline --test kernels -- --nocapture <test-name>
```

Key test names:

- `vulkan_type_matrix`, `gemv_partial_superblocks_and_q2_0`, `int8_gemm_dense_matches_reference`
- `partial_moe_gemm_tiles_match_dense`
- `swiglu_q2_matches_two_swiglu_q`
- `gemvq2_silu_matches_gemvq2_then_hc_silu`
- `hc_fused_kernels_match_unfused_bits`
- `conv_seq_matches_steps`
- `attn_prefill` tests (`attn_prefill_matches_decode`, `attn_prefill_qsa_tile_skip_matches_full_sweep`,
  `attn_prefill_sink_and_window_match_cpu`, `attn_prefill_extreme_first_key`,
  `attn_prefill_q8_kv_is_repeatable`)
- `few_row_float_gemm_matches_reference`
- `deltanet_chunk_matches_steps`, `deltanet_gates_match_ssm_gates`
- `hc_up_mix_q_matches_gemv_then_hc_mix_q`
- `rms_norm_streams_q8_matches_unfused_prefill_gemm`

Bench command:

```bash
target/release/rustingstrata bench \
  --model /path/to/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf \
  --gpu
```

## How to Refresh This Snapshot

```bash
# commits since the tracked base
git log --oneline --reverse 29d5097c..HEAD

# working status
git status --short

# full diff since base
git diff --stat 29d5097c..HEAD

# regenerate Vulkan SPIR-V after shader edits
tools/gen_spirv.sh
```

Note: `tools/gen_spirv.sh` in this tree defaults to `glslc` (verified with Vulkan SDK 1.4.370.0 / Shaderc v2026.5-rc1).
The committed SPIR-V in this branch may also have been rebuilt with the local `glslc`; check with
`STRATA_TEST_BACKENDS=vulkan cargo test --release --offline --test backend -- --nocapture spirv_is_fresh` when
toolchain versions differ.
