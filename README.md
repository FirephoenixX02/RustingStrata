# RustingStrata — MI50 fork

An **AMD Instinct MI50 / Radeon Pro VII (gfx906, Vega 20) optimized fork** of
[RustingStrata](https://github.com/RustingStudio/RustingStrata). This fork keeps the upstream pure-Rust inference engine,
model support, chat page and OpenAI-compatible server, and adds Vulkan optimizations aimed at MI50-class GPUs.

- Fork: https://github.com/FirephoenixX02/RustingStrata
- Upstream: https://github.com/RustingStudio/RustingStrata
- Based on upstream RustingStrata 1.8.9.
- Tested on an AMD Instinct MI50 32 GB (reported as Radeon Pro VII) with Vulkan/RADV, Mesa 26.2.8.

RustingStrata runs GGUF models without ggml or a C++ build step. MoE experts that do not fit in VRAM run on the CPU
alongside the GPU work. Upstream supports CUDA, Vulkan and HIP; on the MI50 this fork targets the Vulkan backend.

Supported models are inherited from upstream: [Qwen3](docs/MODELS.md#qwen-models),
[Qwen3-Next](docs/MODELS.md#qwen-models), [Qwen3.5/3.6](docs/MODELS.md#qwen-models),
[Qwen3.8-Flash-Next](docs/MODELS.md#qwen-models), [Qwen4-35B-A3B](docs/MODELS.md#qwen4-35b-a3b-ud-q5_k_m-395-gb),
[MiniCPM5](docs/MODELS.md#minicpm5-15b-a25b), [Recursive Flint](docs/MODELS.md#recursive-flint),
[Gemma 4](docs/MODELS.md#gemma-4-26b-a4b-ud-q4_k_xl-17-gb),
[DeepSeek-V4.1-Flash](docs/MODELS.md#deepseek-v41-flash-iq2_xxs-249-gb),
[GLM-5.3-Flash](docs/MODELS.md#glm-53-flash-ud-q2_k_xl-119-gb),
[Hy4-flash](docs/MODELS.md#hy4-flash-iq2_siq2_xxs-85-gb), [Hy4.1-flash](docs/MODELS.md#hy41-flash),
[Inkling 2 Mini](docs/MODELS.md#inkling-2-mini-iq4_nl-176-gb),
[Kolibri 1.1](docs/MODELS.md#kolibri-11-q4_k_m-434-gb),
[GigaChat 4](docs/MODELS.md#gigachat-4-37b-a4b-q4_k_m-23-gb),
[Muse Glimmer 1.5](docs/MODELS.md#muse-glimmer-15-30b),
[NemoChonk Nano](docs/MODELS.md#nemochonk-nano-95b-a7b-iq2_m-35-gb-q4_k_m-59-gb-mxfp4-60-gb),
[Spark V1](docs/MODELS.md#sparkv1-10m-a7m)
and [Ternary Bonsai 2](docs/MODELS.md#ternary-bonsai-2-2b-and-9b-ptq1_0).
The GGUF types and the notes for each model are in [docs/MODELS.md](docs/MODELS.md).

## MI50 optimizations in this fork

The MI50 is a wave64 (gfx906) card without cooperative-matrix support, so the fork concentrates on Vulkan kernels and
launch-overhead reductions that matter there:

- Coalesced/warp-cooperative GEMV decode paths for Q2_0, Q4_1/Q5_1, IQ1, IQ2, IQ3 and IQ4 GGUF types, plus paired
  quantized GEMM decode across the remaining quant types. Validation covers the 33-type Vulkan type matrix.
- Fused Vulkan kernels to cut dispatches: `swiglu_q2`, `gemvq2_silu`, `hc_write_norm`, `rms_norm_streams`, `hc_mix_q`,
  fused GDN `conv_seq` state/snapshot updates and DeltaNet gates inside the prefill path.
- MoE prefill improvements: partial `gemmi` tiles skip padded rows, and small dense float GEMMs use a chunked GEMV
  path so the GPU is not left mostly idle.
- Prefill attention improvements: direct f16 KV-tile loads, cached QSA mask words with early tile skip, and a
  streamlined online softmax.
- Fused kernels were validated against their unfused counterparts bit for bit where applicable, and Qwen4-35B-A3B
  validation runs kept MTP acceptance at 384/384.

### MI50 validation snapshot

From the latest fork validation runs on the MI50 with Vulkan/RADV, Qwen4-35B-A3B Q4_K_M:

| Workload | Result |
|---|---:|
| Prefill, pp 512 | ~342 tok/s |
| Prefill, pp 4096 | ~818 tok/s |
| Decode, tg 128 | ~63–66 tok/s |

These are orientation numbers from commit validation runs; real speed depends on context, quant type, MTP settings
and what else is using the GPU. Upstream NVIDIA benchmark tables remain in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Install

Build from source so the MI50 Vulkan optimizations are included:

```bash
git clone https://github.com/FirephoenixX02/RustingStrata.git
cd RustingStrata
cargo build --release     # binary: target/release/rustingstrata
```

Requirements: Rust 2024 edition (Rust 1.95 or newer). On Windows install the Visual Studio C++ Build Tools first.

The upstream install scripts, prebuilt releases and AUR package point at **upstream** RustingStrata and do not contain
this fork's MI50 optimizations. Likewise, `rustingstrata update` replaces the binary with the newest upstream release;
skip it (or build from this fork again) if you want to keep the MI50 kernels.

### GPU requirements

On the MI50, use Vulkan with RADV:

```bash
rustingstrata serve --model path/to/model.gguf --gpu --backend vulkan
```

`--gpu` picks CUDA when it loads, else Vulkan. `--backend cuda`, `--backend vulkan` or `--backend hip` chooses one.

| Backend | Needs |
|---|---|
| Vulkan (MI50 target) | Vulkan 1.3 driver with RADV on Linux, subgroup size 64, shaderFloat64. Tested on MI50 32 GB (Radeon Pro VII) with RADV Mesa 26.2.8. |
| CUDA (inherited) | NVIDIA driver with the CUDA NVRTC library. Pascal (sm_61), Volta (sm_70), Turing (sm_75) and Ampere or newer (sm_80+). |
| HIP (inherited, experimental) | ROCm runtime with hiprtc (`libamdhip64.so`, `libhiprtc.so`). Upstream targets RDNA here, not the MI50; see [docs/HIP.md](docs/HIP.md). |

- The Vulkan backend is the supported path for this fork. A Vulkan driver missing a required feature is refused at
  start with the list of what it lacks.
- `STRATA_VERBOSE=1` prints the driver line, including coherent memory, cooperative matrix and extension support.
- The CUDA path still needs NVRTC (`libnvrtc.so`, or `nvrtc64_130_0.dll` / `nvrtc64_120_0.dll` on Windows). CUDA 13
  dropped Pascal and Volta, so a P40 or V100 needs the 12.x toolkit. `STRATA_NVRTC` names another library file.
- Upstream notes on AMD cards, driver switches and known issues are in [docs/AMD.md](docs/AMD.md). That document
  mostly records upstream reports; this fork's MI50 changes are summarized above.

Every GPU tried upstream is in [docs/SUPPORTED_GPUS.md](docs/SUPPORTED_GPUS.md).

### Uninstall

Delete the binary and the data folders. The models folder can be large: keep it if other tools use the files.

```bash
rm ~/.local/bin/rustingstrata           # or wherever you copied the fork binary
rm -r ~/.cache/rusting_strata           # kernels, calibration, expert profiles
rm -r ~/.local/share/rusting_strata     # downloaded models, usage stats
```

Windows (PowerShell):

```powershell
Remove-Item -Recurse "$env:LOCALAPPDATA\Programs\RustingStrata", "$env:LOCALAPPDATA\rusting_strata"
Remove-Item "$([Environment]::GetFolderPath('Programs'))\RustingStrata.lnk"
$d = "$env:LOCALAPPDATA\Programs\RustingStrata"
[Environment]::SetEnvironmentVariable('Path', ((([Environment]::GetEnvironmentVariable('Path','User')) -split ';') -ne $d) -join ';', 'User')
```

`XDG_CACHE_HOME`, `XDG_DATA_HOME` and `--models-dir` move these folders. Models that the chat page found in the
Hugging Face or llama.cpp cache stay there.

## Quick start

Run `rustingstrata` with no arguments, or double-click `rustingstrata.exe` on Windows. It starts a server on
http://127.0.0.1:8080 and opens the chat page. The chat page downloads models from Hugging Face and switches between
the models in your models folder.

Any app that takes an OpenAI-compatible address can use `http://127.0.0.1:8080/v1` (Open WebUI, Jan, SillyTavern,
code editors).

`rustingstrata interface` asks a few questions in the terminal, prints the command they make and runs it.

With flags:

```bash
M=path/to/model.gguf

rustingstrata serve --gpu --backend vulkan --open   # the chat page; it downloads models
rustingstrata calibrate --model $M --dry-run       # preview what calibrate will measure
rustingstrata calibrate --model $M                 # once per model and machine: finds the fastest settings
rustingstrata chat --model $M --gpu --backend vulkan    # --think false turns thinking off, --temp 0.7 samples
rustingstrata generate --model $M --gpu --backend vulkan --prompt "Write a haiku about rivers." -n 128
rustingstrata serve --model $M --gpu --backend vulkan --addr 127.0.0.1:8080
rustingstrata serve --model $M --gpu --backend vulkan --pretty --graph --status-interval 250ms
rustingstrata bench --model $M --gpu --backend vulkan --pp 512,4096 --tg 128
```

Without `--gpu` the model runs on the CPU reference, which is slow and meant for checking. On a machine without a
usable GPU, use `--fast-cpu`. DeepSeek, GLM, Hy4 and Inkling 2 open the GPU by themselves.
[Spark V1](docs/MODELS.md#sparkv1-10m-a7m) runs on the CPU without extra flags.

For MI50 debugging, `STRATA_VERBOSE=1` shows the selected device and feature support. The AMD testing switches in
[docs/AMD.md](docs/AMD.md) (for example `STRATA_VK_DP4`, `STRATA_VK_ATTN_BUDGET`, `STRATA_VK_NO_COOP`) apply to the
Vulkan backend as upstream documents them.

## Docs

The documentation below is inherited from upstream and may describe NVIDIA or upstream-only setups unless noted.

- [USAGE.md](docs/USAGE.md): every command and flag, the chat page, the server API, prompt caching, several GPUs.
- [MODELS.md](docs/MODELS.md): supported models and GGUF types, and the notes for each model.
- [HOSTING.md](docs/HOSTING.md): running a server for other people.
- [RPC.md](docs/RPC.md): running the first layers on a GPU in another machine.
- [CALIBRATION.md](docs/CALIBRATION.md): `rustingstrata calibrate` and the file it writes.
- [BENCHMARKS.md](docs/BENCHMARKS.md): upstream model comparisons against llama.cpp. Older runs are in the
  [benchmark history](docs/README.md#benchmark-history).
- [SUPPORTED_GPUS.md](docs/SUPPORTED_GPUS.md), [AMD.md](docs/AMD.md), [HIP.md](docs/HIP.md): tested GPUs, AMD
  notes and the HIP backend.
- [VISION.md](docs/VISION.md): image input. [LORA.md](docs/LORA.md): LoRA adapters.
- [ROADMAP.md](ROADMAP.md): upstream plans. Ideas from users are welcome.

## Development

```bash
cargo build --release
cargo test --release      # GPU tests need the model: STRATA_MODEL=path/to/model.gguf
python -I tools/parity.py $M --extra="--gpu --backend vulkan" --tag gpu   # agreement with llama.cpp
```

Validation of the MI50 fork has focused on the Vulkan kernel tests, the 33-type quant type matrix, fused-vs-unfused
bit checks and Qwen4-35B-A3B bench/MTP acceptance. The command line is in `src/main.rs`, the HTTP server in
`src/serve.rs`, the CPU reference forward in `src/model.rs`, the GPU forward in `src/gpu_model.rs` and the Vulkan
backend (where the MI50 work lives) in `src/vulkan/`. Upstream also has `src/cuda/` and `src/hip/`.

## License

RustingStrata is released under the [RustingStrata License 1.0](LICENSE.md), copyright Vasyl Trefilov as the original
author. This fork is distributed under the same license and keeps that attribution. You may use, modify and distribute
it, including for commercial services, as long as you keep the license and credit Vasyl Trefilov as the original
author. You may not sell RustingStrata itself.
