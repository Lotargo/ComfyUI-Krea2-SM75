# ComfyUI-Krea2-SM75

**English** · [Русский](README.ru.md)

**Automatic, RGB-identical CUDA acceleration for supported Krea 2 workflows on NVIDIA Turing (SM75).**

> **Not a graph node:** this extension currently registers `NODE_CLASS_MAPPINGS = {}` and activates automatically at ComfyUI startup. It patches Krea 2 `Attention.forward`, `RMSNorm.forward`, and `SingleStreamBlock.forward` in place after strict version, source-hash, and runtime checks. There is no custom node to search for or add in the workflow editor.

> **ComfyUI Manager status:** this repository includes `pyproject.toml`, `requirements.txt`, and a safe `install.py` hook, so you can install it via **ComfyUI Manager → Install via Git URL**. It is not yet published to the **Comfy Registry** (needs a registered `PublisherId` in `pyproject.toml`), and no prebuilt `.dll`/`.so` binaries are shipped in releases. If the CUDA toolchain is unavailable when `install.py` runs, it logs instructions and keeps stock PyTorch active.

An early archived series with the original Moody v4 checkpoint recorded about **49.43 s per image**. Direct W4A4 ConvRot conversion (from our companion [SM75 Quant Lab](https://github.com/Lotargo/sm75-quant-lab)) plus this extension brought warm **896 × 1152** generation (8 steps) down to **13.889 s** on an RTX 2070 Super (8 GiB VRAM). With W4A4 weights held fixed, our CUDA kernels cut execution time by a further **15.55%**, and **15/15 matched renders** retained exact native RGB (including warm-ups).

[Install from source](#install-from-source) · [Compatibility](#compatibility) · [Example workflows](#example-workflows) · [Comparison with Turing Utils](#comparison-with-turing-utils) · [Cloud validation](#cloud-validation) · [Raw evidence](benchmarks/comparison.md) · [Krea2 Fast (SM75)](https://github.com/Lotargo/ComfyUI-Krea2-Fast-SM75) · [INT8 CLIP Fast (SM75)](https://github.com/Lotargo/ComfyUI-INT8-CLIP-SM75) · [Strata Forge Releases](https://github.com/Lotargo/sm75-llm-lab/releases)

## Install from source

Build in the Python environment that launches ComfyUI.

- **CUDA Toolkit 13.0** (`nvcc` on `PATH`).
- **Windows:** Visual Studio 2022 with **MSVC 14.43**, run from an x64 Developer PowerShell for that toolset.
- **Linux:** CUDA-compatible C++ compiler and `nvcc` on `PATH`.

From your ComfyUI directory:

```powershell
cd custom_nodes
git clone https://github.com/Lotargo/ComfyUI-Krea2-SM75.git
cd ComfyUI-Krea2-SM75
git clone https://github.com/NVIDIA/cutlass.git cutlass
git -C cutlass checkout da5e086dab31d63815acafdac9a9c5893b1c69e2
python build.py --cutlass cutlass
```

The build writes three libraries into the extension folder:

- **Windows:** `grouped.dll`, `edge.dll`, `blocks.dll`
- **Linux:** `libgrouped_sm75.so`, `libedge_sm75.so`, `libblocks_sm75.so`

Restart ComfyUI and check the server log for:

```text
[Krea2-SM75] ready, guarded FP16 attention
[Krea2-SM75] ready, guarded FP16 block operations
[Krea2-SM75] ready, guarded 0-ULP INT8 ConvRot specialization
```

Keep `__init__.py`, `grouped.py`, `edge_ops.py`, `block_ops.py`, `block_patch.py`, `int8_patch.py`, and the three compiled platform libraries together in the extension directory. Linux compilation and loading passed for all three libraries; the T4 cloud series ran the equivalent Linux adaptation of the previous revision. [Build verification](https://github.com/Lotargo/sm75-quant-lab/blob/main/evidence/cloud/linux-portability-verification.json).

### Controls and logs

- Keep using your normal Krea 2 graph and the standard **Load Diffusion Model** node.
- The first run on a new tensor shape performs an exact PyTorch equality check and logs `verified L=...` (attention), an operation-specific `verified` line (block ops), or `INT8 ... Turing GEMM verified` (0-ULP INT8 ConvRot), so the first frame can be slower.
- Every 224 accelerated calls or blocks, the log prints running counts.
- **Attention only (disable block kernels):** set `KREA2_SM75_BLOCKS_DISABLE=1` before starting ComfyUI.
- **Disable INT8 exact specialization:** set `KREA2_SM75_INT8_DISABLE=1` before starting ComfyUI.
- **Disable everything (stock ComfyUI):** create an empty file named `DISABLED` inside the extension folder or set `KREA2_SM75_DISABLE=1`, then restart.

### ComfyUI Manager and Registry status

Included packaging files:

- `pyproject.toml` (PEP 621 + `[tool.comfy]` metadata; uncomment and set your `PublisherId` from `registry.comfy.org` before running `comfy node publish`).
- `requirements.txt` (empty by design so host `torch` / `comfy-kitchen` pins are not disturbed).
- `install.py` (automatically runs `build.py` when SM75, `torch 2.13.0+cu130`, `nvcc`, and MSVC/`cl` on Windows are present; otherwise prints manual instructions and exits `0` cleanly).

To install via **ComfyUI Manager → Install via Git URL**, paste `https://github.com/Lotargo/ComfyUI-Krea2-SM75`. Prebuilt binaries are not published yet, so Windows users without an active VS 2022 Developer environment should run `python build.py --cutlass cutlass` manually afterwards.

Remaining steps for public Comfy Registry listing:

1. Set your registered `PublisherId` in `pyproject.toml`.
2. Decide whether to ship prebuilt Windows/Linux binaries via GitHub Releases (optional).
3. Decide whether to keep the automatic startup patch (`NODE_CLASS_MAPPINGS = {}`) or expose an explicit opt-in node (similar to `WanExactSM75` in the lab repo).

## Compatibility

This extension enforces **strict startup pins**. If any pin differs, it logs a warning and leaves stock ComfyUI execution untouched:

- **GPU:** NVIDIA Turing, compute capability **7.5**, FP16 attention.
- **OS:** Windows x64 or Linux x86_64.
- **PyTorch:** `2.13.0+cu130` (exact match checked in `__init__.py`, `block_patch.py`, and `int8_patch.py`).
- **comfy-kitchen:** `0.2.42` or `0.2.45` (exact match).
- **ComfyUI:** `0.47.3` (`e99239b`) or `0.50.0` with `DynamicVRAM` (`comfy-aimdo 0.6.2`; SHA-256 verified for `comfy/ldm/krea2/model.py`, `comfy/ldm/flux/math.py`, and `comfy/ldm/modules/attention.py`).
- **Model shape:** Krea 2 with 48 query heads, 12 K/V heads, head dim 128, batch size 1, sequence length **2048–12288**, and the supported reference mask.

On the first eligible shape, device, and mask kind, attention and block ops are checked against PyTorch for exact equality. Unsupported calls or failed checks fall back to stock PyTorch.

Pixel equality here means identical decoded RGB against stock ComfyUI **with the same checkpoint, workflow, and seed**. Changing weight precision (quantization) is covered separately in [SM75 Quant Lab](https://github.com/Lotargo/sm75-quant-lab#step-2-quantize-directly-from-the-cleanest-available-source).

## Example workflows

Both importable graphs use nine **standard** ComfyUI nodes (no custom nodes), fixed seeds, 8 Euler/simple steps, CFG 1, and an `896 × 1152` latent. They require converted weights produced separately with SM75 Quant Lab.

| Workflow | Positive text tokens | Seed |
|---|---:|---:|
| [Krea 2 W4A4](workflows/krea2-w4a4.json) | 42 | 27001 |
| [Krea 2 W4A4, long prompt](workflows/krea2-w4a4-long.json) | 638 | 27003 |

Expected model files:

| ComfyUI model directory | Expected filename |
|---|---|
| `models/diffusion_models/` | `Krea2Turbo18plusv4-W4A4-ConvRot-from-F32.safetensors` |
| `models/text_encoders/` | `qwen3vl_4b-INT8-ConvRot.safetensors` |
| `models/vae/` | `qwen_image_vae.safetensors` |

Obtain the original diffusion checkpoint from its author, and the scaled FP8 [source text encoder](https://huggingface.co/Comfy-Org/Krea-2/blob/main/text_encoders/qwen3vl_4b_fp8_scaled.safetensors) and [Qwen Image VAE](https://huggingface.co/Comfy-Org/Krea-2/tree/main/vae) from the Krea 2 distribution. Convert them locally using portable **[Strata Forge](https://github.com/Lotargo/sm75-llm-lab/releases)** (download `Strata-Forge-*-win64.zip` from Releases, no need to clone `sm75-llm-lab`; use either `Strata Forge.exe` GUI or `strata-forge.exe` CLI):

```powershell
.\strata-forge.exe original-krea2.safetensors your_krea2-W4A4-ConvRot.safetensors --safetensors-format w4a4_convrot --device auto
.\strata-forge.exe qwen3vl_4b_fp8_scaled.safetensors qwen3vl_4b-INT8-ConvRot.safetensors --safetensors-format int8_convrot --device auto
```

Place the files in the folders above (or select your own compatible Krea 2 checkpoint and encoder in the loaders) using the default weight dtype. Model weights are not included in this repository.

Both workflows were exported, re-imported, and rendered in ComfyUI 0.47.3, matching the recorded native RGB hashes. [Workflow verification](workflows/verification.json).

## What this extension implements

This repository is the runtime component of [SM75 Quant Lab](https://github.com/Lotargo/sm75-quant-lab). Acceleration comes from two separate stages:

- **Weight conversion (in SM75 Quant Lab):** direct BF16/F32 -> native INT8 / W4A4 ConvRot conversion using comfy-kitchen ConvRot primitives, with reconstruction-error and payload checks. On Moody v4, direct BF16 -> INT8 cut sampled relative L2 weight error from `3.7475%` (earlier FP8 route) to `0.8998%`; direct BF16 -> W4A4 improved relative L2 error from `17.088%` to `16.541%` versus the intermediate INT8 route.
- **CUDA specialization (this repo):** grouped FP16 attention avoiding K/V copies, fused Q/K RMSNorm + RoPE + attention gating, and fused single-stream block normalization, modulation, and gated residuals preserving intermediate FP16 rounding.

The historical 49.425 s Moody v4 median comes from 12 jobs in two archived sessions on the original released checkpoint (per-job graph settings unavailable). In the controlled pre-unlock Turbo v4 series (896 × 1152, 8 steps, CFG 1, matched seeds):

| Weight representation | File size (GB) | Warm full-job median |
|---|---:|---:|
| FP16-labelled source* | 24.98 | 43.67 s |
| Our INT8 ConvRot | 13.79 | 24.00 s |
| Our W4A4 ConvRot | 7.54 | **16.66 s** |

*\*Contains 0.665 GB of FP8 tensors. INT8 in this early series came from Q8_CR losslessly repacked into safetensors; W4A4 was converted directly from F32. Conversion and native execution cut warm time by 45.0% (INT8) and 61.9% (W4A4).* [Matched quantization report](https://github.com/Lotargo/sm75-quant-lab/blob/main/evidence/krea2-pre-unlock-20261220-report.md) · [Conversion and repacking history](https://github.com/Lotargo/sm75-quant-lab/blob/main/docs/history.md#keeping-the-same-int8-weights-in-safetensors).

![Moody Krea 2 v4 portrait comparison, seed 26001: INT8 ConvRot, W4A4 via FP8/INT8, and W4A4 direct from BF16](benchmarks/images/portrait-moody-v4-seed26001.png)

![Krea 2 Turbo 18plus v4 portrait comparison, seed 26000: F32 source, INT8 ConvRot, and W4A4 ConvRot](benchmarks/images/portrait-turbo-v4-seed26000.png)

On close-up portraits, **F32**, **INT8**, and **W4A4** keep very similar pose, face, and framing (with slightly softer skin/freckle detail and minor background shifts under W4A4). On wider scenes like the station test below, W4A4 can shift geometry more noticeably while INT8 stays close to BF16/FP8.

> **Practical guideline:** in our tested scenes, W4A4 works well for fast portrait iteration and non-architectural subjects where exact rigid geometry is not critical; when strict architecture, perspective, or fine object details matter, INT8 is the safer choice. Always compare both on your own seeds. The underlying methodology (native ConvRot + direct conversion + exact SM75 kernels) is general, while these public scripts and kernels target the checked Krea 2 shapes.

## Comparison with Turing Utils

Matched test against [ComfyUI Turing Utils](https://github.com/wjie98/comfyui-turing-utils/blob/0b5218fb38ea533bff02658c267ca69273e0cec2/README.md) (`0b5218f`, kernel package `0.48.0` for SM75) on the same RTX 2070 Super with identical converted W4A4 weights, text encoder, prompts, seeds, and sampling settings. Native ComfyUI and Krea2-SM75 use the standard loader; Turing Utils uses its ConvRot loader with `force_int8_gemm=false`.

### Moody v4 | 896 × 1152

| Runtime | Warm full-job median | Identical RGB pairs |
|---|---:|---:|
| Native ComfyUI, our W4A4 | 16.447 s | Reference |
| **Krea2-SM75** | **13.889 s** | **3/3** |
| Turing Utils W8A8 | 13.427 s | 0/3 |
| Turing Utils Sage | 13.775 s | 0/3 |
| Turing Utils SDPA | 16.477 s | 3/3 |

![Five matched 1 MP renders from seed 27001, showing identical output for native ComfyUI, Krea2-SM75 and Turing SDPA](benchmarks/images/moody-1mp-seed27001.png)

Krea2-SM75 cut time by 15.55% versus native execution. W8A8 finished 0.462 s faster here while altering composition and details in every matched image.

### Resolution scaling

| Resolution | Native ComfyUI | Krea2-SM75 | Turing W8A8 |
|---|---:|---:|---:|
| 896 × 1152 | 16.447 s | 13.889 s | 13.427 s |
| 1232 × 1632 | 41.544 s | 35.270 s | 29.198 s |
| 1504 × 2000 | 77.900 s | 65.324 s | 49.662 s |

![End-to-end timing comparison and scaling by resolution](benchmarks/images/moody-timing.png)

The 1 MP row uses three-run medians; higher resolutions have one matched warm measurement each. Krea2-SM75 matched native RGB at all three resolutions. [3 MP image comparison](benchmarks/images/moody-3mp-seed27001.png).

### Long prompts | Turbo v4, 638 text tokens

| Runtime | Warm full-job median | Identical RGB pairs | Median RGB SSIM |
|---|---:|---:|---:|
| Native ComfyUI, our W4A4 | 19.841 s | Reference | 1.000 |
| **Krea2-SM75** | **16.963 s** | **3/3** | **1.000** |
| Turing Utils W8A8 | 15.825 s | 0/3 | 0.553 |
| Turing Utils Sage | 16.323 s | 0/3 | 0.476 |
| Turing Utils SDPA | 20.147 s | 3/3 | 1.000 |

![Long-prompt outputs from all five configurations with the same seed 27003](benchmarks/images/turbo-long-seed27003.png)

Both W8A8 and Sage executed their kernels on the 638-token text sequence and the 4670-token joint sequence. In the short Turbo series (42 tokens), traced W8A8 text attention fell back because 42 is below the split-attention kernel's 64-token minimum. On the two shared seeds between short and long Turbo series, W8A8's time lead over Krea2-SM75 grew from **0.453 s to 1.111 s**, while its median SSIM against native dropped from `0.688` to `0.574`. Krea2-SM75 kept exact RGB.

![Time and native-image fidelity with 42 and 638 text tokens](benchmarks/images/turbo-prompt-length.png)

[Short-prompt Turbo comparison](benchmarks/images/turbo-short-seed27001.png) · Full-size PNGs for long-prompt seed 27003 ([native](examples/long-638/stock.png), [Krea2-SM75](examples/long-638/krea2-sm75.png), [W8A8](examples/long-638/turing-w8a8.png), [Sage](examples/long-638/turing-sage.png), [SDPA](examples/long-638/turing-sdpa.png)) · [Full per-seed report (61 jobs, 42 warm)](benchmarks/comparison.md) · [Machine-readable evidence](benchmarks/turing-utils-comparison.json).

## Cloud validation

Reproduced on two independent Tesla T4 workers (Colab and Kaggle) with identical checkpoints, graphs, prompts, and seeds per pair. All **44/44 paired T4 images matched stock RGB**, including initial runs and the exact laptop-encoder check.

Official Turbo warm full-job medians at 896 × 1152, 8 steps:

| GPU and series | Published FP8 scaled (s) | Our INT8, native → SM75 (s) | Our W4A4, native → SM75 (s) |
|---|---:|---:|---:|
| Colab T4 | 56.042 | 41.908 → 37.142 | 27.883 → **21.702** |
| Kaggle T4, initial format series | 54.994 | 41.007 | 27.081 |
| Kaggle T4, corrected loader rerun | n/a | 42.078 → 37.447 | 25.955 → **22.683** |
| Colab L4, native Ada | 16.804 | 13.431 | **9.805** |

On Colab T4, conversion + native execution saved 28.1584 s and our additional kernels saved 6.1816 s (61.28% total reduction; 82% of saving came from conversion + native execution). On L4, a separate native BF16 check took 20.374 s.

| Our W4A4 conversion of official Turbo | Colab native → SM75 | Kaggle corrected native → SM75 |
|---|---:|---:|
| 896 × 1152 | 27.883 → **21.702 s** | 25.955 → **22.683 s** |
| 1232 × 1632 | 68.323 → **55.951 s** | 69.101 → **55.492 s** |
| 1504 × 2000 | 124.809 → **99.041 s** | 124.853 → **98.551 s** |

![Official Krea 2 Turbo on Colab T4, same seed and different weight representations](benchmarks/images/cloud-krea2-quality-seed27001.png)

| Our exact Turbo18plus v4 W4A4 | Colab T4 native → SM75 | Kaggle T4 native → SM75 | Colab L4, native Ada |
|---|---:|---:|---:|
| 896 × 1152 | 25.806 → **21.697 s** | 25.890 → **21.736 s** | 9.879 s |
| 1248 × 1600 | 67.102 → **55.316 s** | 66.698 → **54.296 s** | 23.493 s |
| 1536 × 1952 | 123.787 → **97.101 s** | 121.816 → **95.267 s** | 39.326 s |

The 1 MP rows are three-run warm medians; larger sizes are single matched warm runs. Cross-device RGB hashes differed even with identical weight files, while within each T4 worker the extension preserved exact RGB. Full-size 896 × 1152 Colab T4 PNGs for seed 26011 ([stock](examples/cloud-t4-26011/stock.png), [Krea2-SM75](examples/cloud-t4-26011/krea2-sm75.png)) both decode to RGB SHA-256 `8bc64c933f10959961c8f2639caca863a61d98d50a104ea8962b276f10d7d2ae`.

[Exact v4 images on T4](benchmarks/images/cloud-turbo-v4-quality-seed26011.png) · [Exact local pipeline on laptop and T4](benchmarks/images/local-kaggle-exact-pipeline.png) · [Official Turbo on L4](benchmarks/images/cloud-l4-krea2-quality-seed27001.png) · [Exact v4 on L4](benchmarks/images/cloud-l4-turbo-v4-quality-seed26011.png) · [Full cloud report](https://github.com/Lotargo/sm75-quant-lab/blob/main/evidence/cloud-validation-20261221.md) · [Cloud data](https://github.com/Lotargo/sm75-quant-lab/blob/main/evidence/cloud-validation.json) · [Cloud reproduction](https://github.com/Lotargo/sm75-quant-lab/blob/main/docs/reproduce.md#reproduce-the-cloud-series).

## Earlier attention-only measurements

<details>
<summary>Turbo v4, Moody v4, and Edit paired runs</summary>

The earlier Turbo v4 series used our W4A4 checkpoint with prior normalization and residual kernels enabled on both sides. The Moody v4 attention-only runs disabled those earlier kernels on both sides.

| Workflow | Reference (s) | SM75 (s) | Time saved |
|---|---:|---:|---:|
| Turbo 896 × 1152 | 15.249 | 13.975 | 8.4% |
| Turbo 1248 × 1600 | 39.107 | 35.100 | 10.2% |
| Turbo 1536 × 1952 | 72.840 | 64.165 | 11.9% |
| Moody v4 W4A4, 896 × 1152 | 16.447 | 15.701 | 4.5% |
| Moody v4 W4A4 Edit | 70.512 | 60.652 | 14.0% |

The first Turbo row uses medians of three warm pairs; the others use one matched pair each. All images and compared intermediate DiT tensors matched. [Turbo report](https://github.com/Lotargo/sm75-quant-lab/blob/main/evidence/krea2-exact-attention-sm75-20261221.md) · [Moody and Edit report](https://github.com/Lotargo/sm75-quant-lab/blob/main/evidence/krea2-moody-sm75-20261221.md).

</details>

## Companion repositories

- [ComfyUI-Krea2-Fast-SM75](https://github.com/Lotargo/ComfyUI-Krea2-Fast-SM75) - opt-in per-model accelerator node (`Krea2 Fast (SM75)`) and model-agnostic `Krea2_SM75_Master.json` workflow for higher throughput via controlled approximation (`auto` INT8 attention, zero-prefetch residual step caching, `TextFusion` cache, `cfg_fast`, and fused W4A4/INT8 CUDA kernels), kept separate from this RGB-identical core.
- [ComfyUI-INT8-CLIP-SM75](https://github.com/Lotargo/ComfyUI-INT8-CLIP-SM75) - opt-in `INT8 CLIP Fast (SM75)` node accelerating ConvRot256 INT8 text/VL encoders (e.g. Qwen3-VL-4B INT8) by 2.5x-3.4x via SM75 W8A16 WMMA.
- [Strata Forge (SM75 LLM Lab Releases)](https://github.com/Lotargo/sm75-llm-lab/releases) - portable Windows GUI & CLI converter (`Strata-Forge-*-win64.zip`, source in [`dense_converter/`](https://github.com/Lotargo/sm75-llm-lab/tree/main/dense_converter)) for native ComfyUI `ConvRot INT8`/`W4A4`, direct `Qwen3-VL` (`BF16`/`FP8` -> `INT8`), and FP32 `LoRA` baking (plus `GGUF` for LLMs). *(Only the **Strata Forge** release is needed for ComfyUI; **Strata Studio** is for Strata LLM serving.)*
- [sm75-quant-lab](https://github.com/Lotargo/sm75-quant-lab) - public benchmarks, research scripts, and cloud validation. For speed-first approximate acceleration kept separate from this bit-exact reference, see the [fast SM75 report](https://github.com/Lotargo/sm75-quant-lab/blob/main/evidence/krea2-fast-sm75-20261224.md).

Note: `ComfyUI-Krea2-SM75` pins `comfy-kitchen` `0.2.42` or `0.2.45` for its ComfyUI runtime.

[Apache-2.0](LICENSE) · [Attribution](NOTICE.md)
