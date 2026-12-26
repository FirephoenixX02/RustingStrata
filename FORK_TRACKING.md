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
| **Current local `main`** | `fa65929d` (code/build tip) + fork-tracking docs |
| **Published `origin/main`** | `11bacfe0` (first 13 Vulkan optimizations) |
| **Commits ahead of base** | 20 Vulkan + 4 CPU optimization commits + 1 build commit + 12 docs |
| **Last update** | 2026-12-26 |
| **Target GPU** | AMD Radeon Pro VII / MI50 (gfx906, RADV Vega20), Vulkan |
| **Target CPU** | Intel Xeon Gold 6240R (Cascade Lake-SP, 24C/48T, AVX-512/VNNI, 35.75 MiB L3), see Hardware Targets |
| **Validation model** | Qwen4-35B-A3B Uncensored AD-Q4_K_M on Vulkan, greedy bench with MTP |

## Summary

The 20 Vulkan commits are kernel or dispatch-path optimizations aimed at gfx906 / MI50-class GPUs, which are wave64
and do not have cooperative-matrix support. They cover quantized GEMV/GEMM decode paths, dispatch fusion for Qwen4exp
hyper-connections and Gated DeltaNet, fewer/cheaper launches, prefill attention tile improvements, and fused norm+RoPE
with M-RoPE support.

The fork currently has **37 commits ahead of base**: 20 Vulkan optimizations, 4 CPU optimization commits, 1 build
commit and 12 fork-tracking/doc commits. All Vulkan commits are validated against the relevant kernel/CPU tests, and
the first 18 plus the recent `ff9f9364`/`47cde518`/`6c0d7000`/`fa65929d` commits were benchmarked on Qwen4-35B-A3B
Q4_K_M with MTP draft acceptance remaining **384/384**. The recent CPU changes are within ~1–2% run-to-run noise on
Qwen4 because this run keeps ~99.4% expert hit rate; see the 2026-12-26 verification table above.

This fork also targets the **Intel Xeon Gold 6240R** host CPU (the GPU expert worker / CPU MoE side), with the first
CPU optimizations now committed (`272deafc`, `17553146`) and measured on the Xeon.

## Hardware Targets

### GPU: AMD Radeon Pro VII / Instinct MI50 (gfx906, Vega 20)

- Vulkan/RADV, wave64, no cooperative-matrix support; target of the 18 committed Vulkan optimizations above.

### CPU: Intel Xeon Gold 6240R (Cascade Lake-SP)

From `lscpu` (2026-12-26):

| Property | Value |
|---|---|
| Model | Intel(R) Xeon(R) Gold 6240R CPU @ 2.40GHz (family 6, model 85, stepping 7) |
| Topology | 1 socket, 24 cores, 48 threads (SMT2), 1 NUMA node; CPUs 0-47 online |
| Clocks | 2.40 GHz base, 4.00 GHz max turbo (current scaling 61%; per-CPU MHz varies) |
| L1d / L1i | 32 KiB / 32 KiB per core (768 KiB total each; 64 B line, 8/8-way) |
| L2 | 1 MiB per core (24 MiB total; 16-way) |
| L3 | 36,608 KiB (~35.75 MiB) shared, 11-way |
| Memory | 6-channel DDR4; ~140 GB/s max theoretical memory bandwidth (user-provided target); 187 GiB visible RAM |
| ISA flags | SSE4.2, AVX, AVX2, FMA, BMI1/2, AVX-512 F/DQ/CD/BW/VL, AVX-512 VNNI (no native AVX-512 BF16/FP16) |
| Other | Microcode 0x5003901; VT-x, hyperthreading |

CPU optimization scope for this fork: CPU expert worker paths and CPU MoE kernels, AVX-512 / AVX-512 VNNI
vectorization, 24C/48T threading/affinity, L2/L3 cache blocking, and memory-bandwidth-aware streaming for the 6-channel
DDR4 host. The CPU commits cover AVX-512VL/VNNI integer dot kernels, VNNI dispatch for K-quants/Q8_0, Q5_K 8-row
prefill tiles, grouped hybrid-prefill path tiles for Q4_K/Q5_K/Q6_K/Q3_K/Q2_K/Q8_0 experts, and cache/streaming work
(per-thread reusable tile scratch, next-group/next-block prefetch, longer 64-row prompt-prefill chunks); threading
tests confirm 24 physical cores beat 48 SMT threads on this memory-bound host. Further cache/streaming tuning and
worker-path work remain open.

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
| 19 | `272deafc` | `cpu: add 8-activation AVX-512VL dot kernels for K-quants and Q8_0` | Add bit-exact `dot8` paths for Q4_K, Q5_K, Q6_K and Q8_0 so CPU experts decode each weight block once for eight activations instead of twice via `dot4`; selected at runtime for AVX-512VL/VNNI (`STRATA_DOT8=0` opts out). | Extended `dot8_matches_single_dots` (bit-identical to `int_dot`), `multi_expert_scratch_matches_experts_multi_bits` with gl=9/10; `dotn_bench` on Qwen3.6-35B-A3B Q4_K_XL (8 tokens): Q4_K 500 -> 426 ns/row, Q5_K 142 -> 124 ns/row, Q6_K 148 -> 133 ns/row |
| 20 | `17553146` | `cpu: dispatch VNNI dots and add Q5_K prefill tiles` | Wire explicit VNNI (`vpdpwssd`/`vpdpbusd`) Q4_K/Q5_K/Q6_K/Q8_0 single/4/8-activation kernels into `int_dot`/`int_dot4`/`int_dot8` when AVX-512VL/VNNI is present (`STRATA_VNNI=0` opts out). Align Q5_K AVX2/VNNI dot float order with the scalar and SSSE3 kernels so all paths are bit-identical. Add a Q5_K 8-row prefill tile (`q5k_x8`) used from 12 activations up. | New `vnni_dots_match_avx2_bits` (1/4/8 activations, 2560 and 288 values); `x8_tiles_match_dots` with Q5_K for maddubs/VNNI; all 28 `cpu_moe` tests, `tests/cpu_moe`, `tests/deepseek_synthetic`; Qwen4 bench MTP 384/384, pp512 369.7 tok/s, pp4096 845.2 tok/s, tg128 70.7/66.5 tok/s; `ds_cpu_bench` Q5_K 8-row tile 40.9 vs 49.8 ms at 16 tokens and 64.5 vs 95.0 ms at 32 tokens |
| 21 | `ff42d613` | `build: raise release codegen-units from 1 to 48` | Use all available compile workers for the release crate: build wall time 4m48s at 136% CPU -> 1m29s at 1256% CPU. | Qwen4 bench unchanged within run-to-run noise: pp512 365.6 -> 365.3 tok/s, pp4096 848.6 -> 847.2 tok/s, tg128 70.3/66.1 -> 70.2/66.1 tok/s |
| 22 | `ff9f9364` | `vulkan: fuse prefill and M-RoPE q/k norm with rope` | Extend `rms_norm` with M-RoPE section metadata (`mpm/mnt/mny/mnz`, push constants still fit in 128 bytes) and expose `rms_norm_rope_mrope` / `rms_norm_rope_mrope_segments` through `Backend`. Use fused norm+rope for Qwen3.5-style q/k prefill (including per-segment image rows) and M-RoPE decode; keep `kv_store` separate where rope and KV positions can differ. Covers the missing M-RoPE norm+rope fusion from donor `eeba2cad3`. | `norm_rope_and_gate_ops_match_cpu` on Vulkan: new `rms_norm_rope_mrope` (including q_gate stride 160) and `rms_norm_rope_mrope_segments` bit-identical to unfused `rms_norm` + `rope_mrope`/`rope_mrope_segments`; `cargo test --lib` 556 passed (5 unrelated pre-existing failures in CUDA kernel-name/serve progress/model fixture tests). Bench verification 2026-12-26 in table above. |
| 23 | `47cde518` | `cpu: tile grouped MoE prefill experts` | Use the existing 8-row quantized prefill tiles in `MultiExpertScratch` for grouped hybrid CPU-prefill experts instead of only per-row dot8/dot4. Add `rows_x8_at` for non-contiguous token groups (no activation copy) and apply tiles to gate/up and down rows with the existing thresholds (Q4_K/Q8_0 from 2 tokens, Q6_K/Q3_K/Q2_K from 8, Q5_K from 12), keeping small-batch verify specializations and odd-row tails on the existing path. | `cpu_moe` unit tests 28 passed / 1 ignored (including `rows_x8_at` with non-contiguous order and `MultiExpertScratch` Q4_K/Q5_K/Q6_K cases at 12 and 17 tokens per expert); `tests/cpu_moe` 3 passed / 1 ignored; `tests/deepseek_synthetic` 4 passed / 1 ignored. Bench verification 2026-12-26 in table above. |
| 24 | `6c0d7000` | `cpu: reuse tile scratch and prefetch expert rows` | Keep the 8-row prefill tile in a per-thread scratch buffer instead of allocating per chunk, prefetch the next 8-row group before repacking, prefetch the next weight block in Q4_K/Q5_K/Q6_K row dots for CPU decode, and use 64-row prompt-prefill chunks when a layer request has at least 32 tokens. | `cpu_moe` unit tests 28 passed / 1 ignored (including scratch reuse and 33-token `MultiExpertScratch` prompt case); `tests/cpu_moe` 3 passed / 1 ignored; `tests/deepseek_synthetic` 4 passed / 1 ignored. Bench verification 2026-12-26 in table above. |
| 25 | `fa65929d` | `vulkan: split visible and masked prefill attention loops` | Hoist `allvis` out of the per-key loop in `attn_prefill_tile`: fully visible tiles run a branch-free key loop, masked/partial tiles keep the original guarded loop; arithmetic and key order unchanged. | All `attn_prefill` Vulkan kernel tests passed (64/128/256 head dims, QSA mask/tile skip, sink/window, q8 repeatability); two Qwen4 bench runs: pp512 356.3–357.2, pp4096 843.8–843.9 tok/s, tg128 70.4–70.6 / 65.8–66.5 tok/s, MTP 384/384. |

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
| After CPU commits (`17553146`, `ff42d613`) | 369.7 | 845.2 | 70.7 / 66.5 | 384/384 |

The reference row is the older pre-fusion profile/bench snapshot; expert placement and CPU/GPU scheduling still cause some
run-to-run variance. All optimization commits kept MTP acceptance at 384/384.

### 2026-12-26 benchmark verification of recent commits

Same model/machine/command (`bench --model ... --gpu`, calibrated chunk 4096, mtp 1, short 32, threads 24), run in
sequence with one build per commit:

| Commit | pp512 (tok/s) | pp4096 (tok/s) | tg128 short/long (tok/s) | MTP |
|---|---:|---:|---:|---:|
| `c2b4752f` (pre-norm-fusion baseline) | 352.3 | 827.9 | 67.9 / 63.4 | 384/384 |
| `ff9f9364` (norm + M-RoPE rope fusion) | 352.1 | 831.0 | 67.9 / 63.9 | 384/384 |
| `47cde518` (CPU grouped MoE prefill tiles) | 346.9 | 813.6 | 67.2 / 61.4 | 384/384 |
| `6c0d7000` (CPU scratch/prefetch/64-row chunks), sweep | 348.3 | 816.6 | 67.2 / 62.2 | 384/384 |
| `6c0d7000`, two additional repeat runs | 350.6–355.0 | 828.9–830.4 | 67.2–67.4 / 63.4–63.7 | 384/384 |
| `fa65929d` (split visible/masked prefill attention loops), two runs | 356.3–357.2 | 843.8–843.9 | 70.4–70.6 / 65.8–66.5 | 384/384 |

- Run-to-run variance is about 1–2%; the norm+RoPE fusion is neutral-to-slightly-positive (pp4096 827.9 -> 831.0,
  tg long 63.4 -> 63.9), while the CPU tile/scratch changes are within the noise band on Qwen4 because only ~0.6% of
  expert hits miss VRAM in this run (`STRATA_Q4K_X8=0` control also measured 345.6 / 813.6 / 66.7 / 62.4). Keep the CPU
  changes but do not claim an end-to-end Qwen4 win from them; they need a CPU-heavy/less-resident expert split or the
  Xeon microbenchmark to show their benefit.
- `fa65929d` measured 843.8–843.9 tok/s pp4096 in two consecutive runs (preceding same-machine runs 827.8–830.4);
  run-to-run GPU state still affects decode, so treat the attention split as a small positive prefill change. An
  attempted `gemmi_dp` shared-load hoist (keep each `nt` weight tile across both `mt` halves) measured pp4096
  827.8 -> ~808.5 in A/B and was reverted (likely wave64 register/scheduling pressure).
- `STRATA_VK_PROF=1` (`--reps 1`) shows `_barrier_gap` 1367.56 ms / 23.5% (21005 timestamp gaps; likely inflated by
  per-dispatch timestamp queries) above `gemmi_dp g4096` 660.68 ms / 11.4%, `attn_prefill_tile g2048` 655.22 ms /
  11.3%, `gemmi_dp g128` 566.43 ms / 9.7%, `deltanet g128` 429.39 ms / 7.4%, and `gemmi_dp g1024` 315.50 ms / 5.4%.
- `STRATA_VERBOSE=1` on Qwen4 (`--reps 1`): `worker busy 230.8 µs/token, worker stalls 0`, mailbox traffic
  84 GPU writes / 5248 host routing reads (fast path off, 4866/10496 experts resident). With ~99.5% hit rate the CPU
  worker is only ~0.2 ms of a ~15 ms token, so handoff overlap is not the bottleneck on this workload; the fallback
  GPU prefill work is next.
- Xeon `ds_cpu_bench Q4_K,Q5_K,Q6_K,Q8_0 24 8` at `6c0d7000` (clocks still varying): prefill 48x8 Q4_K 24.4 ms,
  Q5_K 31.4 ms, Q6_K 28.6 ms, Q8_0 27.4 ms; decode fused Q4_K 1.63 ms (52.1 GB/s), Q5_K 1.67 ms (62.2 GB/s),
  Q6_K 1.76 ms (70.5 GB/s), Q8_0 2.02 ms (79.4 GB/s). Treat as orientation numbers, not a tight comparison with the
  earlier table below.

### Existing baseline numbers from the repository (for future reference)

These are the benchmark numbers already present before the CPU-optimization round; keep them for comparison.

**GPU / Vulkan profile (Qwen4-35B-A3B Q4_K_M, pp4096, Radeon Pro VII, `STRATA_VK_PROF=1`):**

| Kernel / phase | Pre-attention-tile/deltanet profile | Latest fork profile |
|---|---:|---:|
| `attn_prefill_tile` | ~1452 ms | ~1295 ms |
| `deltanet` | ~1273 ms (earlier run ~790 ms) | ~674 ms |
| `gemmi_dp` (all shapes) | dominant prefill compute | dominant prefill compute |
| `rms_norm_streams` | ~154 ms | ~145 ms |
| `hc_write` / `hc_mix` | ~86 / ~73 ms | ~79 / ~71 ms |

Earlier Qwen4 bench reference before the 2026-12-25 ports: pp512 ~314.7 tok/s, pp4096 ~745.2 tok/s,
tg128 ~35.3 tok/s. The latest committed Vulkan numbers are the pp512 353.0 / pp4096 837.5 / tg128 66.4/62.7 row above.

**CPU expert microbenchmarks from `docs/DEEPSEEK_L40S.md`** — `ds_cpu_bench`, prefill step of 48 experts × 8 tokens,
6 threads on the documentation development machine (not the Xeon Gold 6240R; do not mix these with a later Xeon
measurement):

| Quant | x86-64-v3 kernels | Runtime AVX-512VL copy | Native build |
|---|---:|---:|---:|
| Q2_K | 27.7–27.8 ms | 21.6–22.1 ms | 19.0–20.3 ms |
| IQ1_M | 42.0–42.4 ms | 36.0 ms | 34.9–35.0 ms |
| IQ2_XXS | 30.2–31.1 ms | 29.1–29.5 ms | 27.3–27.5 ms |
| Q4_K | 32.9–34.6 ms | 35.2–35.5 ms | 28.5–29.2 ms |

`docs/DEEPSEEK_L40S.md` also notes that the build does not change decode here because decode is memory-bandwidth
limited; `STRATA_AVX512=1` is opt-in and was not measured on Intel Xeon.

**CPU-only model numbers from `docs/BENCHMARKS.md`** (Inkling 2 Mini reference machine, RTX 3060 host, not the Xeon):

| RustingStrata CPU-only | Prefill 64 / 512 / 2048 tokens | Decode after 64 / 512 / 2048 tokens |
|---|---:|---:|
| tok/s | 47.5 / 49.8 / 48.2 | 11.8 / 11.6 / 10.9 |

### Xeon Gold 6240R CPU measurements (2026-12-26)

`ds_cpu_bench <types> 24 8` on the Xeon (24 physical cores, 8 tokens/expert). Clocks were varying around 60% of the
4.0 GHz maximum and runs have noticeable variance; use these as orientation numbers, not tight benchmarks.

| Quant | 1-thread dot (GB/s) | 1-thread dot4 (ns/row) | Decode separate (ms / GB/s) | Decode fused (ms / GB/s) | Prefill 48x8 (ms / tok-exp/s) |
|---|---:|---:|---:|---:|---:|
| Q4_K (VNNI on) | 12.34 | 461 | 1.58 / 53.9 | 1.32 / 64.1 | 21.8 / 17,651 |
| Q4_K (VNNI off) | 14.10 | 452 | 1.76 / 48.2 | 1.32 / 64.4 | 17.7 / 21,729 |
| Q5_K (VNNI on) | 13.52 | 471 | 1.70 / 61.2 | 1.53 / 67.9 | 26.5 / 14,518 |
| Q5_K (VNNI off) | 13.75 | 496 | 1.86 / 55.7 | 1.44 / 72.0 | 26.0 / 14,756 |
| Q6_K (VNNI on) | 12.93 | 525 | 1.90 / 65.2 | 1.64 / 75.6 | 26.1 / 14,710 |
| Q6_K (VNNI off) | 13.66 | 505 | 2.11 / 58.6 | 1.69 / 73.3 | 25.4 / 15,119 |
| Q8_0 (VNNI on) | 18.02 | 643 | 1.96 / 82.0 | 1.78 / 89.9 | 23.8 / 16,144 |
| Q8_0 (VNNI off) | 13.70 | 734 | 2.23 / 71.8 | 1.90 / 84.4 | 23.7 / 16,199 |

- **VNNI** improves the single/4-activation kernels and most decode rows (e.g. Q8_0 1-thread dot 13.70 -> 18.02 GB/s,
  Q8_0 decode 2.23 -> 1.96 ms), while prefill with 8 tokens/expert is dominated by memory bandwidth and stays near flat.
  End-to-end Qwen4 is similarly GPU/bandwidth-bound, so the CPU commit is neutral-to-small-positive there.
- **Q5_K 8-row tile** (`matvec_rows`): 8 tokens/expert 28.0 vs 26.2 ms (tile slower, so it is gated to `n >= 12`),
  16 tokens 40.9 vs 49.8 ms, 32 tokens 64.5 vs 95.0 ms, 64 tokens 125.0 vs 187.3 ms.
- **Thread scaling:** 24 physical cores beat 48 SMT threads: `ds_cpu_bench Q5_K` prefill 26.5 vs 33.3 ms, fused
  decode 1.53 vs 1.99 ms; Qwen4 bench `--threads 24` vs `--threads 48`: pp512 369.7 vs 370.5 tok/s, pp4096 845.2 vs
  843.0 tok/s, tg128 70.7/66.5 vs 66.3/62.2 tok/s. Keep the default physical-core count.

## Next Plan

### 0. Profile and benchmark the newly ported opts first — done 2026-12-26

Measured `ff9f9364`, `47cde518`, `6c0d7000` and `fa65929d` against `c2b4752f` on Qwen4/Q4_K_M/Vulkan with
`bench --gpu`, `STRATA_VK_PROF=1`, `STRATA_VERBOSE=1`, and Xeon `ds_cpu_bench Q4_K,Q5_K,Q6_K,Q8_0 24 8`. Results are
in the 2026-12-26 verification table above: norm+RoPE fusion is neutral-to-slightly-positive, the CPU changes are
within run-to-run noise on this high-hit-rate Qwen4 run, and the prefill attention loop split measured a small positive
prefill change. Keep the CPU changes for lower-hit-rate/CPU-heavy runs and revisit thresholds only if a CPU-bound
workload shows a loss.

### 1. GPU/CPU handoff overlap for hybrid decode — measured, not the bottleneck on high-hit Qwen4

`STRATA_VERBOSE=1` shows `worker busy 230.8 µs/token, worker stalls 0` with ~99.5% expert hit rate (4866/10496
experts resident): the CPU worker is only ~0.2 ms of a ~15 ms token. `_barrier_gap` in the timestamp profile is
likely inflated by the per-dispatch timestamp queries themselves. Revisit handoff overlap only on a low-hit-rate or
CPU-heavy split where worker busy/wait is a material fraction of token time; the steps remain: signal the CPU worker
earlier, prefetch next missed experts, overlap gate/up with resident GPU work, and batch/align mailbox transfers.

### 2. Next: GPU prefill work for resident experts

Since handoff is small on the current Qwen4 split, take the next largest kernel item: the **GPU repacked MoE/MMQ
prefill path** for resident experts (start with Q4_K/Q8_0 MoE and MMQ decode/prefill planes from item 1 below).

## Deferred / Not Ported

### `qsa_select` parallel radix-select bin search — NOT ported

The MI50 top-k radix-select parallel bin search was attempted in `qsa_select.comp` (replacing the serial 256-bin scan
with a suffix scan over the histogram). The attempt was **not committed and has been reverted completely**:
`src/vulkan/shaders/qsa_select.comp` and `src/vulkan/spv/qsa_select.spv` are back at their previous committed versions.

Reason: the kernel caused a Vulkan driver hard crash (`radv: GPUVM fault detected`, lost logical device/context) during
the QSA tests. Do **not** port or re-try this optimization unless it is redesigned and validated from scratch.

## Missing Optimizations to Port from llama.cpp-MI50

The following list is derived from the donor fork `../llama.cpp-MI50` (`gfx906/mi50-optimization`,
`FORK_TRACKING.md` and current commits). Status is relative to the 19 Vulkan commits above; items marked
"partial/covered" need no direct port unless a gap is found on Vulkan.

### 1. Weight repack / planar layouts (largest remaining item)

MI50's main decode win is a load-time weight repack buffer type with plane layouts, used by coalesced matvecs,
repacked MMQ prefill GEMMs, MoE and fused gate/up paths. Not started on Vulkan.

- **Core repack infrastructure and plane layouts**
  - Q4_K/Q5_K/Q6_K/Q8_0/Q3_K/Q5_1/Q4_0/IQ-family weight repacking into nibble/scale/superblock planes (`GGML_CUDA_REPACK`, per-type switches).
  - Repacked `MUL_MAT` decode matvec and repacked int8 MMQ tile GEMM for prefill.
  - Repacked MoE / 3D expert-stack and 2D weight × 3D activation broadcast support.
  - Repacked gate/up/GLU fusion (`cuda: re-enable the repacked gate/up/GLU fusion`).
  - Batched repacked decode columns / narrow batches / verify paths (`batched repacked matvec`, Q8_0 2–8 columns, Q5_K/Q6_K/Q8_0 `ncols`, small-batch paths up to 16 tokens).
  - Repack MUL_MAT_ID route and activation cache; sibling matvec grouping; merged dense Q8_0/F32 matvecs sharing an activation; one-column broadcast folding; flattening contiguous `src1` slices.
  - Repacked Q2_0/Q2_K planes: `9f3a607b89` (repack Q2_0/Q2_K), `574cb29be8` (drop per-half sums from Q2_0 matvec), `82c0b0b561` (split Q2 row over fewer lanes), `5bf0e99d4c` (keep two rows of the GEMM micro-tile live and factor Q2_0 epilogue), `e98e6ab1ff` (transpose Q2 GEMM LDS tiles), `c5519983a6` (batch decode columns in Q2 repacked matvec), plus the `xq` slot growth fix while capturing (`f72481a9a5`).
  - MXFP4 repack (`5758ad7bc9`, 16 B split-half nibbles + 1 B e8m0 scale per 32-weight block) for dense/MoE decode, narrow batches, MMQ tiles and fused gate+up GLU.
  - Related load-time BF16→F16 upload conversion repack (`d2685bff2`, relevant where the target has no fast BF16 compute; assess Vulkan applicability).

**Why not yet:** this is a large upload/format/arena change touching weight storage, all decode/MMQ/MoE dispatch paths and graph caching. It needs a coordinated Vulkan layout, host upload path, kernel family and bit-exactness tests. The donor's gain is primarily decode bandwidth and prefill GEMM efficiency; on this Qwen4 run decode was mostly CPU-expert/handoff-bound, so measure on a GPU-resident model before investing here.

### 2. Partial MoE tile column skip + wider MoE tile width

- MI50 `da1f688d02`: skip dot-product columns at/past `j_sup` (partial MoE tile padding) for Q8_0/NVFP4 `J <= 64` DP4A tiles, and on GCN widen the MoE prefill tile width to `max(1.5 * mean, 32)` rounded to 16 from 4 tokens/expert (pp512 +42% on Ling-3.0-tiny Q8_0 MoE).
- The Vulkan fork already has `2ed5b3bf` (skip padded rows in partial `gemmi` tiles), but not the column-side skip / wider MoE tile policy. Needs mapping to Vulkan `gemmi`/`gemmi_dp` tile lists and Q8_0/NVFP4 paths.

### 3. F32 GEMM / F32 matvec paths

- Full register-blocked F32 GEMM (`2595f8731`, 64×64 tile, 4×4 outputs/thread, k-major LDS float4) and skinny-M F32 GEMM (`98013f751`, M ≤ 16) plus plain-FMA F32 GEMM (`a0ce9cf3e`).
- F32 matvec specializations: one wave per row for routers / GDN beta/alpha (`bc4c2bb17`), few long rows with one workgroup per row (`01f0e8c56`), all loads issued up front for K=2560 (`45794e4fa`), chunked `CH` float4 loads (`553e28205b`, CH=9/6/4) and extending the F32 NC range to 128 columns for few-row gates / 32 for routers.
- `4406f1b71` F32 GEMM chunk destination-row-stride write fix; `b54d2b4d2` hipblas default (not directly applicable to Vulkan).

**Partial/covered:** `06511878` already ported a chunked `gemv_f` path for dense float GEMMs with `rows <= 16`, `cols >= 2048` (chunks of 16 columns). The remaining gap is general-row F32 chunk/NC paths and a true register-blocked F32 GEMM. Beware bit-exactness: Vulkan float GEMM currently deliberately uses the f16-operand path (`gemm_f_dp`) to match cross-backend tolerances/tests; a real F32 GEMM changes the multiplication math and needs test/tolerance agreement.

### 4. Attention / FATTN

- Full software-pipelined KQ prefetch from MI50's tile kernel (`fattn-tile.cuh` SW-pipelined k-steps; hides ~31% LDS wait). Vulkan's scalar tile path already has mask/softmax fast paths and the transposed half2 K/V tile (`5b7b0907`), but not the full pipelined KQ loop.
- Native `q8_0`/`q4_0` FATTN tile selection / in-kernel dequant decode tile (MI50 `2dedec7ed`, `5223e6bef`, and related FATTN work). **Mostly covered in Vulkan:** `KV_MODE`/`VKV_MODE` support f16, q8, q4, q2, q5 and turbo modes in the Vulkan attention kernels; only the MI50-specific FATTN tile/GQA scheduling differences remain to assess.
- `kv_rows` per-slice/window list variants in tile/vector attention (`109b425b8`, `f39a975c7`); Vulkan uses its own window/step indexing, so only port if a concrete KV-row-list gap exists.
- FATTN tile GQA-limit / occupancy tuning experiments were measured and mostly reverted in MI50; not a priority.

### 5. GDN (Gated DeltaNet)

- **Already covered/equivalent in Vulkan:** in-kernel DeltaNet gates (`11bacfe0`), fused conv/state/snapshot update (`ff2df503`, `conv_seq`), and GDN q/k l2 norm handled together by `l2_norm` over `2*nk` heads. MI50's GDN prologue gate (`1d129575f9`) is a CUDA graph fusion trade-off; Vulkan applies gates directly in `deltanet` and skips `ssm_gates` on the single-slot path.
- **Possible remaining:** MI50's fused recurrent conv step for decode/verify (`7dc8d80bdc`, CONCAT + state-tail CPYs + SSM_CONV→SILU with GET_ROWS elision) and the gate `ADD→UNARY→MUL` + beta `SIGMOID` fusion (`38bb5ee050`). RustingStrata's `conv_silu`/`conv_seq` and `deltanet` cover the arithmetic in one launch for the normal paths; check rows-mode/per-slot table paths if the extra graph fusions matter.
- **DeltaNet block staging** (`deltanet_seq` shared K/Q/V staging) was ported in `baab6641`; do not repeat.

### 6. RMSNorm / norm + rope

- MI50 vectorized `float4` RMSNorm and fused RMSNorm+MUL (`e65c33084`, `257a4eb74`) — Vulkan `rms_norm` already keeps four scalar loads in flight and has `rms_norm_q`/fused residual/RoPE/KV-store modes, but the donor's `float4` vectorization is not ported because changing the summation partition/order can break bit-exact cross-backend results. Port only with an exact-order-preserving design.
- **Ported in `ff9f9364`:** RMS_NORM + ROPE fusion for M-RoPE/IMRoPE (`eeba2cad3`, `d54cd025dd`) and normal prefill q/k norm+rope. Vulkan `rms_norm` now takes M-RoPE section metadata and fuses rotation into the norm launch for single-token decode and per-segment prefill; `kv_store` stays separate where rope and KV positions differ.
- `rms_norm_streams_q8` / `hc_norm_xq` and `hc_up_mix_q8_0` are already ported in `50cecd2c`/`dbf91ed2`.

### 7. Top-k / router / misc MoE

- **Radix top-k parallel bin search** (`8355cd56d`, `c3a98910d2`): missing for sampling/top-k. The attempted QSA variant (`qsa_select`) is explicitly **not ported** (see below); any port must target the right consumer and be revalidated from scratch.
- Deterministic radix top-k/gather variants from furnace round 2 (`01a6f0ce6`): missing if sampling top-k determinism/tie order needs the donor algorithm.
- Router/top-k DPP lane-move butterfly (`42571eefb`): CUDA DP-specific, Vulkan already uses subgroup max/min reductions; likely not worth porting.
- Shared-expert gate tail fusion (`0a03edf27`, guards `dbd94a61e`/`49fe0f131`): Vulkan has `moe_combine_seq` / shared-expert paths; verify whether any tail remains before porting.
- `GET_ROWS` short-row packing (`84e34bd1d`) and dim-0 concat transpose (`d838f70a6`): RustingStrata has no ggml graph/GET_ROWS op; likely not applicable.

### 8. Batching / cache / infrastructure items from the furnace port list

These are mostly tied to the repacked/CUDA path; port only alongside item 1 or where a matching Vulkan path exists:

- Small-batch/verify paths up to 16 tokens (`60456aa94`, `26b5ade28`), split-K/short-row Q8_0 and MoE GLU (`c9a3f602d`, `60456aa94`).
- Q8_0 fused GLU and per-graph activation cache (`eeab2d030`); Q8_0/F32 multi-matvec grouping (`7d862d9fa`, `a8ee04e73`, `d162bc263`).
- MoE route cache / direct in-kernel expert routing for `n_tokens <= 8` (`40c80a0c4`, `aa7196db7`).
- `BF16 -> F16` upload repack (`d2685bff2`), per-type K-quant repack switches (`07b3f01f6`), HIP fast-math/compile flags and CUDA MMQ tile-table sweeps (`c040102e2`, `bc41cd8c18`, `db82d9b9ff`) are CUDA/HIP implementation details; only port if Vulkan has an equivalent knob.

### 9. Explicitly NOT ported

- **`qsa_select` parallel radix-select bin search.** The attempted replacement of the serial 256-bin scan in
  `qsa_select.comp` caused a Vulkan driver hard crash (`radv: GPUVM fault detected`, lost logical device/context)
  during the QSA tests. The change was **reverted completely and is not in any commit**; `qsa_select.comp` and
  `qsa_select.spv` are back at their previous committed versions. Do not re-port this variant without a redesign and
  fresh validation.

## Validation Commands Used

Representative targeted kernel tests:

```bash
STRATA_TEST_BACKENDS=vulkan cargo test --release --offline --test kernels -- --nocapture <test-name>
```

CPU tests and microbenchmark:

```bash
cargo test --release --offline --lib cpu_moe::tests -- --nocapture
cargo test --release --offline --test cpu_moe -- --nocapture
cargo test --release --offline --test deepseek_synthetic -- --nocapture
target/release/examples/ds_cpu_bench Q4_K,Q5_K,Q6_K,Q8_0 24 8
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
- `norm_rope_and_gate_ops_match_cpu` (includes `rms_norm_rope_mrope` and `rms_norm_rope_mrope_segments`)
- CPU: `vnni_dots_match_avx2_bits`, `x8_tiles_match_dots`, `dot8_matches_single_dots`,
  `int_dots_match_dequant`, `group_rows_match_single_dots`, `multi_expert_scratch_matches_experts_multi_bits`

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
