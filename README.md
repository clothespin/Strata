<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h1 align="center">Looped Qwen3.8-Flash-Next — Strata Fork + vLLM Plugin</h1>

<h3 align="center">Run powerful AI on your own computer.</h3>
<p align="center">Chat, code and work with images, locally.</p>

<p align="center">
  <strong>First public trained recurrent-depth adapter for frozen <code>Qwen3.8-Flash-Next</code> (<code>125B-A6B</code> MoE + <code>51.2B</code> PLE)</strong><br/>
  <code>268 MB</code> FP32 overlay (<code>70.2M</code> params = <code>0.056%</code> of base) · Zero base-weight edits · Switchable depth <code>T = 1 / 2 / 3</code> at runtime
</p>

<p align="center">
  <a href="https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next"><img src="https://img.shields.io/badge/HuggingFace-Adapter%20%2B%2064k%20Evals-FFD21E?logo=huggingface&logoColor=000" alt="HuggingFace Model"></a>
  <a href="https://huggingface.co/alesha-pro/Qwen3.8-Flash-Next-abliterated-GSQ-RCO-Strata-GGUF"><img src="https://img.shields.io/badge/HuggingFace-Uncensored%20GSQ--RCO%20Kit-FF6B35?logo=huggingface&logoColor=fff" alt="Uncensored GSQ-RCO Kit"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-0ab887" alt="MIT license"></a>
</p>

<p align="center">
  <a href="https://github.com/Niko1221/Strata/releases/latest"><img src="https://img.shields.io/github/v/release/Niko1221/Strata?label=download&color=0ab887" alt="Download Strata"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="MIT license"></a>
  <a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=fff" alt="Sponsor Strata on GitHub Sponsors"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Support Strata on Buy Me a Coffee"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="docs/lang/README.zh-CN.md">简体中文</a> · <a href="docs/lang/README.ja.md">日本語</a> · <a href="docs/lang/README.de.md">Deutsch</a> · <a href="docs/lang/README.fr.md">Français</a> · <a href="docs/lang/README.es.md">Español</a> · <a href="docs/lang/README.pt-BR.md">Português</a> · <a href="docs/lang/README.pl.md">Polski</a></sub></p>

<p align="center">
  <a href="#quick-start">Quick Start</a> ·
  <a href="#full-64k-paired-benchmark-731-items">64k Benchmarks</a> ·
  <a href="#consumer-gpu-performance-1-amp-2-rtx-3090">RTX 3090 Speed</a> ·
  <a href="#models">Models</a> ·
  <a href="#install"><b>Install</b></a> ·
  <a href="#hardware">Hardware</a> ·
  <a href="#tools">Tools</a> ·
  <a href="#help">Help</a> ·
  <a href="docs/LOOPED_ADAPTER.md">Strata Loop Docs</a> ·
  <a href="vllm_looped_qwen38/README.md">vLLM Plugin</a> ·
  <a href="#support-strata">Support</a>
</p>

---

**Free, open source, and yours to run.** Use Strata on your desktop or with your favorite coding tools. No account needed.

This branch (**`feat/looped-qwen4exp`**) is a unified fork of [`Niko1221/Strata`](https://github.com/Niko1221/Strata) containing everything needed to run **Looped `Qwen3.8-Flash-Next`** locally on consumer GPUs and in production on datacenter `vLLM`:

- **Consumer CUDA Engine (`engine/`):** Native `--loop-adapter` support for `Qwen3.8-Flash-Next` with zero base-weight duplication, cuBLAS prefill acceleration, isolated per-pass GDN + QSA state, 8-channel host RAM expert arena, `DFlash2` speculative decoding, and **cyclic multi-GPU `--layer-split`** inside the recurrent core.
- **Zero-Fork Datacenter Plugin (`vllm_looped_qwen38/`):** Drop-in `vllm.general_plugins` package for `vLLM 0.34+` FP8 (`H100` / `H200`) with full continuous batching, prefix caching, and CUDA Graphs.

> Because `ckpt_final.safetensors` is a **pure `268 MB` overlay**, your base weights stay 100% frozen — quantization, abliteration (`--control-vector-scaled`), and recurrent depth all stack cleanly at runtime.

---

<a id="quick-start"></a>

## Quick Start

### Option 1: Consumer GPU (`1×` or `2× RTX 3090` + RAM Offload, Strata CUDA)

Build the CUDA `strata` binary from source (Linux / NVIDIA Ampere+ `sm_80`):

```bash
git clone -b feat/looped-qwen4exp https://github.com/clothespin/Strata.git
cd Strata/engine
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF
cmake --build build --target strata --parallel
```

Download the `268 MB` Stage 2 RLVR adapter and recommended uncensored consumer pack ([`alesha-pro/Qwen3.8-Flash-Next-abliterated-GSQ-RCO-Strata-GGUF`](https://huggingface.co/alesha-pro/Qwen3.8-Flash-Next-abliterated-GSQ-RCO-Strata-GGUF)):

```bash
hf download alesha-pro/Looped-Qwen3.8-Flash-Next \
  ckpt_final.safetensors ckpt_final.json --local-dir ./looped-adapter

hf download alesha-pro/Qwen3.8-Flash-Next-abliterated-GSQ-RCO-Strata-GGUF \
  IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
  IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf \
  Huihui-Qwen3.8-Flash-Next-refusal-direction-r.gguf \
  --local-dir ./flash-next-ablit
```

Run **Uncensored + Looped (`T=2`, `48 -> 64` effective layers)** on `1× 24 GB` GPU + RAM:

```bash
./build/strata \
  --pack /path/to/packs/iq3_s \
  --native ./flash-next-ablit/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
  --ple-gguf ./flash-next-ablit/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf \
  --control-vector-scaled ./flash-next-ablit/Huihui-Qwen3.8-Flash-Next-refusal-direction-r.gguf:1.0 \
  --control-vector-layer-range 4 44 --cvec-mode project --cvec-dir per-layer \
  --expert-profile ../terminal/data/expert-profile.bin \
  --expert-cache auto --prefill auto --max-context 32768 --kv int8 \
  --loop-adapter ./looped-adapter/ckpt_final.safetensors --loop-passes 2 \
  --tokens-file prompt.txt --max-new 512
```

- **2 GPUs (`--gpu 0,2 --layer-split auto`):** Automatically balances the `T`-weighted recurrent core (`K=25` on two equal RTX 3090s with `T=2`) and hops across GPUs cyclically with `98.8%` VRAM expert hit rate (`+23%` decode speed vs 1 GPU).
- **Raw speed on direct non-thinking prompts:** Pass `--loop-passes 1` at runtime for exact stock `T=1` execution.
- Full CLI reference, `DFlash2` speculative setup, and multi-GPU notes: [`docs/LOOPED_ADAPTER.md`](docs/LOOPED_ADAPTER.md).

---

### Option 2: Datacenter `vLLM 0.34+` FP8 (`H100` / `H200`)

Install the zero-fork `vLLM` plugin directly from this repository and serve `Qwen/Qwen3.8-Flash-Next-FP8`:

```bash
pip install "git+https://github.com/clothespin/Strata.git@feat/looped-qwen4exp#subdirectory=vllm_looped_qwen38"

VLLM_LOOPED_CKPT=alesha-pro/Looped-Qwen3.8-Flash-Next:ckpt_final.safetensors \
VLLM_LOOPED_NUM_PASSES=2 \
VLLM_LOOPED_CD_OMEGA=0.0 \
vllm serve Qwen/Qwen3.8-Flash-Next-FP8 \
  --hf-overrides '{"architectures": ["LoopedQwen4ExpForCausalLM"]}' \
  --max-model-len 65536 --port 8000
```

See [`vllm_looped_qwen38/README.md`](vllm_looped_qwen38/README.md) for all environment variables and `LoopedQwen3_5ForCausalLM` (`27B`) support.

---

## Full `64k` Paired Benchmark (`731` items)

Paired evaluation of frozen `Qwen/Qwen3.8-Flash-Next-FP8` (`Stock T=1`) vs. **`Stage 2 RLVR ckpt_final` (`Looped T=2`, `ω=0.0`)** on `vLLM 0.34.0` FP8 (`H200`), `max_tokens = 65,536`, official Qwen3.8 thinking sampling (`temperature=1.0, top_p=0.95, top_k=20`, greedy for EvalPlus Direct). All 731 raw per-item JSONL traces are published in [`alesha-pro/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next/tree/main/eval_flash_full).

| Benchmark (`n`, `64k` cap) | Stock `T=1` | **Looped `T=2` (`Stage 2 RLVR`)** | Score Delta | Token &amp; Wall-Clock Delta |
|---|---:|---:|---:|---:|
| **LiveCodeBench v6** (`175`) | `77.71%` (`136/175`, `26,265` tok, `30` caps, `7,504s`) | **`85.71%`** (`150/175`, `17,479` tok, `11` caps, `7,124s`) | **`+8.00 pp`** (`+18/-4`) | **`-33.5%` tok** (`-5.1%` wall!) |
| **GPQA-Diamond** (`198`) | `91.41%` (`181/198`, `14,062` tok, `6` caps, `4,680s`) | **`91.41%`** (`181/198`, `8,818` tok, `4` caps, `4,495s`) | **`0.00 pp`** (`+5/-5`) | **`-37.3%` tok** (`-3.9%` wall!) |
| **AIME 2025** (`30`) | `96.67%` (`29/30`, `19,059` tok, `1` cap, `1,018s`) | **`93.33%`** (`28/30`, `12,790` tok, `1` cap, `1,122s`) | `-3.34 pp` (`+0/-1`) | **`-32.9%` tok** |
| **HumanEval+ Think** (`164`) | `82.32%` (`135/164`, `648` tok, `0` caps) | **`82.93%`** (`136/164`, `627` tok, `0` caps) | **`+0.61 pp`** (`+5/-4`) | **`-3.2%` tok** |
| **HumanEval+ Direct** (`164`, no-think) | `84.15%` (`138/164`, `252` tok, `0` caps) | `79.88%` (`131/164`, `222` tok, `0` caps) | `-4.27 pp` (`+1/-8`) | `-12.0%` tok |
| **Total (All 5 Suites, `731` items)** | `84.68%` (`619/731`, `37` caps, `13,456s`) | **`85.64%`** (`626/731`, `16` caps, `13,175s`) | **`+0.96 pp`** (`+29/-22`) | **`-34.2%` tok** (`-2.1%` wall!) |

---

## Consumer GPU Performance (`1×` &amp; `2× RTX 3090`)

Measured on `Qwen3.8-Flash-Next` Unsloth `UD-IQ4_XS` (`125B-A6B` MoE + `51.2B` PLE N-gram) with 8-channel host RAM expert arena, `--expert-cache auto`, `--kv int8`, and stock `DFlash2` (`--spec 4 --draft-conf 0.5`), `512` generated tokens (`greedy`):

| Hardware &amp; Mode | Prompt | Prefill | Decode | `DFlash2` Accept | VRAM Hit Rate |
|---|---:|---:|---:|---:|---:|
| **1× RTX 3090 (24 GB)** — Stock `T=1` (48 layers) | `4.4K` tok | `1,743 tok/s` | `132.6 tok/s` | `88.0%` | — |
| **1× RTX 3090 (24 GB)** — **Looped `T=2`** (64 layers) | `4.4K` tok | **`1,205 tok/s`** | **`90.5–92.1 tok/s`** | **`88.5–91.1%`** | — |
| **2× RTX 3090 (`--layer-split auto`, `K=24`)** — Stock `T=1` | `17.3K` tok | `3,390–3,508 tok/s` | `171.5–193.4 tok/s` | `83.7%` | `98.2%` |
| **2× RTX 3090 (Cyclic `--layer-split auto`, `K=25`)** — **Looped `T=2`** | `17.3K` tok | **`2,128–2,149 tok/s`** | **`98–100 tok/s`** (`+23%` vs 1 GPU) | — | **`98.8%`** |
| **2× RTX 3090 (Cyclic `--layer-split 24`, balanced 32/32)** — **Looped `T=2`** | `17.3K` tok | **`2,077–2,149 tok/s`** | **`98–101 tok/s`** (`+23%` vs 1 GPU) | — | — |

---

<a id="models"></a>

## Models

<details>
<summary><img src="docs/media/models/deepseek.svg" width="22" alt="" align="middle"> &nbsp;<b>DeepSeek-V4.1-Flash-1214</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · GSQ-RCO** | IQ1\_S (1.50 bpw, 96.71 GiB), IQ1\_M (1.75 bpw, 112.73 GiB), IQ2\_XXS (2.00 bpw, 129.27 GiB) |

Built-in companions: **DSpark-3 MoE drafter** (7.92 GiB, adaptive on by default), **Engram table** (IQ4\_NL GGUF 103.0 GiB, Q8\_0 GGUF, or official 1214 MXFP8 safetensors 189.1 GiB), and **Vision** (`mmproj-Q8_0` 0.48 GiB / `mmproj-BF16` 0.91 GiB).

Runs directly from GGUF on **12 GiB+ graphics cards** across NVIDIA, AMD, Intel Arc, and Apple Silicon with automatic RAM overflow and a hot-expert VRAM pool.

[DeepSeek-V4.1-Flash-1214 model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · [ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF)

</details>

<details>
<summary><img src="docs/media/models/meta.svg" width="22" alt="" align="middle"> &nbsp;<b>Meta Muse-Glimmer 1.5 30B</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | GSQ-RCO IQ2\_XS (10.23 GiB), IQ2\_S (10.99 GiB), IQ3\_XXS (11.76 GiB), IQ3\_S (12.52 GiB) |
| **Unsloth** | NVFP4 (15.24 GiB), UD-Q4\_K\_XL (14.61 GiB), UD-IQ4\_XS, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0, BF16 |
| **Meta** | INT4-Q4\_K (14.61 GiB) |

Built-in sidecars: **DFlash-2 drafter** (1.53 GiB) and **Vision** (1.91 GiB).

Fits 11–32 GiB graphics cards across NVIDIA, AMD, Intel Arc, and Apple Silicon, and starts on smaller cards with RAM overflow.

[ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) · [Unsloth GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) · [Meta GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)

</details>

<details>
<summary><img src="docs/media/models/mistral.svg" width="22" alt="" align="middle"> &nbsp;<b>Mistral 5 NemoChonk Nano</b></summary>

| Pack | Size | Made for |
| --- | --- | --- |
| **Strata Ultra** | 47.22 GiB | Full quality (47 GiB VRAM + RAM) |
| **Strata Compact** | 35.53 GiB | Smaller setups (40 GiB VRAM + RAM) |

Optional sidecars: **DMTP-5 drafter** (1.00 GiB) and **Vision** (1.62 GiB).

Starts on an 8 GiB graphics card with RAM or SSD overflow, and runs faster with more memory.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata) · [Engine guide](docs/NEMOCHONK.md)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b></summary>

| Pack | Size | Made for |
| --- | --- | --- |
| **Strata Compact** | 11.49 GB | 12 GiB graphics card |
| **Strata Balanced** | 22.64 GB | 24 GiB graphics card |
| **Strata Ultra** | 28.08 GB | 32 GiB graphics card |

**ISTA-DASLab GSQ-RCO (recommended GGUF):** Q3_K_XXS (16.4 GB), Q3_K (18.4 GB), Q3_K_XL (20.1 GB), Q4_K_S (22.0 GB), plus IQ2_S, Q2_K_XL, IQ3_XXS, IQ3_S.

**Unsloth:** UD-Q4_K_XL, UD-IQ4_XS, UD-IQ3_XXS (plus full Unsloth UD/Q8 catalog).

Every pack starts on a 6 GiB graphics card or a Mac with 16 GiB, and runs faster with more memory.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata) · [Model guide](docs/QWEN4_35B.md)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | Q2\_0, IQ2\_XS, IQ3\_XXS, IQ3\_S. [Coder: IQ1\_M](docs/MODELS.md#coder) for coding. |
| **Unsloth** | UD-IQ4\_XS, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0 |
| **Gyro · agentionai** | [Gyro-S, Gyro-M](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF). Lower memory use but slower. |
| **Other options** | [Swift 1.5](docs/MODELS.md#swift-15), [NVFP4](docs/NVFP4.md), [OrcaRouter](docs/ORCA.md) |

[Compare sizes, memory needs and compatibility](docs/MODELS.md).

</details>

<details>
<summary><img src="docs/media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Tencent Hy4-Flash</b></summary>

| Pack | Your RAM | Graphics card |
| --- | --- | --- |
| **SQ-64** | 64 GiB | 8, 12 or 16 GiB |
| **SQ-96** | 96 GiB | 8 or 12 GiB |
| **SQ-128** | 128 GiB | 8 or 12 GiB |

The number in the name is the RAM the pack is made for.

[Hy4-Flash packs on Hugging Face](https://huggingface.co/strata-engine/Hy4-Flash-Strata)

</details>

<details>
<summary><img src="docs/media/models/ling.svg" width="22" alt="" align="middle"> &nbsp;<b>Ling 3.2 Air</b></summary>

| Pack | Size | Made for |
| --- | --- | --- |
| **SQ-96** | 80.88 GiB | 96 GiB+ RAM or 128 GiB unified memory |

Optional sidecars: **MTP drafter** (0.92 GiB) and **Vision** (0.81 GiB).

One pack runs on every supported computer, placing experts on the graphics card, in RAM, or on the SSD as needed.

[Ling-3.2-Air packs on Hugging Face](https://huggingface.co/strata-engine/Ling-3.2-Air-Strata)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.6-35B-A3B · Ornith-1.5-35B-A3B</b></summary>

**Unsloth:** UD-Q4_K_XL, UD-Q6_K_XL, Q8_0. These are the currently documented packs for this model.

**Ornith AI (MIT):** Q4_K_M, Q5_K_M, Q6_K, Q8_0. The same architecture and engine path as Qwen3.6-35B-A3B. Catalog entry from eSPiYa's patch.

[Model guide and compatibility](docs/QWEN36.md) · [Ornith sizes and setup](docs/MODELS.md#ornith-15-35b-a3b)

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/thinking-machines-white.png"><img src="docs/media/models/thinking-machines.png" height="22" alt="Thinking Machines" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

| Provider | Choices |
| --- | --- |
| **Strata** | SQ-20 (19.37 GB), SQ-15 (14.35 GB), SQ-10 (10.47 GB) |
| **GSQ-RCO** | IQ3\_S (11.43 GB) |
| **Unsloth** | UD-Q4\_K\_XL (17.63 GB) |

SQ-20 is made for a 24 GiB graphics card, SQ-15 for 16 GiB and SQ-10 for 12 GiB. A 4 GiB card is enough to start.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · [GSQ-RCO GGUF file](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) · [Unsloth GGUF files](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)

</details>

<a id="the-other-sizes"></a>

Not sure what fits? [Choose a model for your computer](docs/MODELS.md#pick-by-memory).

<a id="install"></a>

## Install

<a id="option-a-the-strata-app"></a>

### Desktop app

**[Download Strata for Windows, Linux or Mac →](https://github.com/Niko1221/Strata/releases/latest)**

Install the app, choose a model, and start chatting. There is one installer for each system. On first start the app
downloads the engine for your graphics card. [Help with the installer](docs/INSTALL.md#the-app).

**Windows (WinGet):**

```powershell
winget install Niko1221.Strata
```

<sub>Files: `Strata-0.2.47-windows-x64-setup.exe` · `Strata-0.2.47-linux-x86_64.AppImage` · `Strata-0.2.47-macos-arm64.dmg`</sub>

<p align="center">
  <img src="docs/media/app-chat.png" width="900" alt="Strata desktop app with a chat and live code preview side by side">
  <br><sub>Chat, files and a live preview in one window.</sub>
</p>

<a id="option-b-the-terminal-one-line"></a>

### Terminal app

Prefer the terminal? Install Strata, then run **`strata launch`**.

<details open>
<summary><b>Install commands</b></summary>

**Linux / Mac**

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
```

**Windows PowerShell**

```powershell
irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

On Windows, open a new terminal afterwards. Then:

```sh
strata launch
```

Follow the prompts to download and start a model. [Terminal guide](docs/TERMINAL_LAUNCH.md).

</details>

<p align="center">
  <img src="docs/media/terminal-monitor.png" width="900" alt="Strata terminal app showing model activity, speed, memory and recent requests">
  <br><sub>Watch your model and hardware while it runs.</sub>
</p>

<a id="build-from-source"></a>

[Build from source](docs/SOURCE_INSTALL.md) · [Docker](docs/DOCKER.md) · [Full install guide](docs/INSTALL.md)

<a id="what-you-need"></a>

## Hardware

| Supported hardware | Guide |
| --- | --- |
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50 series** · Windows & Linux | [NVIDIA setup](docs/INSTALL.md#what-you-need) |
| **NVIDIA GTX 10 (Pascal), Tesla P40, Tesla V100** · Windows & Linux | [Older NVIDIA GPUs](docs/OLDER_GPUS.md) · [V100](docs/NVIDIA_V100.md) |
| **AMD Radeon RX 9060 / 9070 & AI PRO R9700 (RDNA 4), RX 7600 / 7700 / 7800 / 7900 (RDNA 3)** · Windows & Linux | [AMD setup](docs/AMD_HIP.md) |
| **AMD Radeon RX 6700 / 6800 / 6900 (RDNA 2)** · Windows & Linux | [RX 6000 setup](docs/AMD_HIP.md#rdna2-gfx1030) |
| **AMD Ryzen AI Max · Strix Halo** · Windows & Linux | [Strix Halo setup](docs/STRIX_HALO.md) |
| **Intel Arc Pro B70 / B-Series** · [Maxsun](https://www.maxsun.com/) · Windows & Linux | [Intel setup](docs/INTEL_ARC.md) |
| **Apple Silicon · M1 or newer** · macOS | [Mac setup](docs/MAC.md) |
| **NVIDIA DGX Spark** · Linux ARM64 | [DGX Spark setup](docs/DGX_SPARK_LINUX.md) |

<a id="using-it"></a>

## Tools

**Claude Code · Codex CLI · OpenCode · oh-my-pi · pi.dev · Hermes Agent · OpenClaw**, and more through the OpenAI- and Anthropic-compatible APIs.

Run **`strata connect`** to see setup instructions for your tool. [Connection guide](docs/TERMINAL_LAUNCH.md#connect-your-apps-strata-connect).

<a id="guides"></a>
<a id="how-fast-is-it"></a>
<a id="how-does-it-work"></a>
<a id="something-went-wrong"></a>

## Help

[All guides](docs) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Report a bug](https://github.com/Niko1221/Strata/issues/new/choose) ·
[Benchmarks](docs/COMMUNITY_BENCHMARKS.md) · [How it works](docs/HOW_IT_WORKS.md) · [Contribute](.github/CONTRIBUTING.md)

---

## Architecture Summary

- **Recurrent Core:** Core layers `[16..31]` execute `T = 2` (or `T = 3+`) passes wrapped by a 4-stream `HCWorkspaceEntry`, per-step `HCCrossPassMixer`, pre-folded per-pass core LoRAs (GDN `qkv/z/a/b/out`, QSA `q/k/v/o`, MoE router `gate`, shared expert `gate/up/down`), and coda LoRAs on layers `[32..39]`.
- **Stage 1A + 1B:** `1,200` steps (`600` @ `2k` + `600` @ `4k`) distilled on `Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed` + `Jackrong/Qwen3.8-Flash-Next-Distill` with KL + stop-guard (`λ_stop = 0.50`) + `DFlash2` alignment (`λ_dflash = 0.02`).
- **Stage 2 RLVR:** `200` steps of on-policy GSPO RLVR over verified `T=2 / T=3` rollouts.

## Repository Map

- [`docs/LOOPED_ADAPTER.md`](docs/LOOPED_ADAPTER.md) — full `--loop-adapter` flags, cyclic multi-GPU `--layer-split` architecture & benchmark notes
- [`vllm_looped_qwen38/`](vllm_looped_qwen38/README.md) — zero-fork `vLLM` plugin for `LoopedQwen4ExpForCausalLM` and `LoopedQwen3_5ForCausalLM`
- [`engine/`](engine/) — Strata C++20/CUDA engine (`0.1.74` base + looped adapter & cyclic split)
- Upstream Strata documentation: [`docs/MODELS.md`](docs/MODELS.md) · [`docs/SOURCE_INSTALL.md`](docs/SOURCE_INSTALL.md) · [`AGENTS.md`](AGENTS.md)

---

## Sponsors of Strata

<!-- Sponsor logos: one centred row with room for five, each 130 px wide. Add the next sponsor after Olares, with &nbsp;&nbsp;&nbsp;&nbsp; between two logos. -->
<p align="center">
  <a href="https://heylinger.com"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/linger-logo-white.svg"><img src="docs/media/sponsors/linger-logo-color.svg" alt="Linger" title="Linger" width="130" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.maxsun.com/"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/maxsun-logo-white.png"><img src="docs/media/sponsors/maxsun-logo-color.png" alt="Maxsun" title="Maxsun" width="140" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.olares.com/one"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/olares-logo-white.svg"><img src="docs/media/sponsors/olares-logo-color.svg" alt="Olares" title="Olares" width="130" align="middle"></picture></a>
</p>

<a id="support-strata"></a>

## Support Strata

**Help keep local AI open to everyone.** A GitHub sponsorship or a coffee helps fund development and testing on more hardware.

<a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="GitHub Sponsors: sponsor Strata" height="48"></a>
<a href="https://buymeacoffee.com/strataengine"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee: support Strata" height="48"></a>

### Loyal supporters

Thank you to everyone who supports Strata.

<!-- supporters:start (generated from the public GitHub sponsors: one row per level, the biggest supporters first and largest; private sponsors are not listed) -->
<a href="https://github.com/codeconduit-official"><img src="https://images.weserv.nl/?url=github.com/codeconduit-official.png&w=240&h=240&fit=cover&mask=circle&output=png" width="120" height="120" alt="codeconduit-official" title="codeconduit-official"></a>

<a href="https://github.com/kod88vn"><img src="https://images.weserv.nl/?url=github.com/kod88vn.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kod88vn" title="kod88vn"></a>
<a href="https://github.com/router0mail"><img src="https://images.weserv.nl/?url=github.com/router0mail.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="router0mail" title="router0mail"></a>
<a href="https://github.com/kingdonb"><img src="https://images.weserv.nl/?url=github.com/kingdonb.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kingdonb" title="kingdonb"></a>
<a href="https://github.com/Daisame"><img src="https://images.weserv.nl/?url=github.com/Daisame.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="Daisame" title="Daisame"></a>
<a href="https://github.com/monta42"><img src="https://images.weserv.nl/?url=github.com/monta42.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="monta42" title="monta42"></a>
<a href="https://github.com/sudocarlos"><img src="https://images.weserv.nl/?url=github.com/sudocarlos.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="sudocarlos" title="sudocarlos"></a>
<a href="https://github.com/dronemapper-io"><img src="https://images.weserv.nl/?url=github.com/dronemapper-io.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="dronemapper-io" title="dronemapper-io"></a>

<a href="https://github.com/ryan4yin"><img src="https://images.weserv.nl/?url=github.com/ryan4yin.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ryan4yin" title="ryan4yin"></a>
<a href="https://github.com/themactep"><img src="https://images.weserv.nl/?url=github.com/themactep.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="themactep" title="themactep"></a>
<a href="https://github.com/macintog"><img src="https://images.weserv.nl/?url=github.com/macintog.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="macintog" title="macintog"></a>
<a href="https://github.com/vizv"><img src="https://images.weserv.nl/?url=github.com/vizv.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="vizv" title="vizv"></a>
<a href="https://github.com/seoulworker"><img src="https://images.weserv.nl/?url=github.com/seoulworker.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="seoulworker" title="seoulworker"></a>
<a href="https://github.com/jaceknoga"><img src="https://images.weserv.nl/?url=github.com/jaceknoga.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jaceknoga" title="jaceknoga"></a>
<a href="https://github.com/dacendale"><img src="https://images.weserv.nl/?url=github.com/dacendale.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="dacendale" title="dacendale"></a>
<a href="https://github.com/rbravo7054"><img src="https://images.weserv.nl/?url=github.com/rbravo7054.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="rbravo7054" title="rbravo7054"></a>
<a href="https://github.com/jackyini"><img src="https://images.weserv.nl/?url=github.com/jackyini.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jackyini" title="jackyini"></a>
<a href="https://github.com/moruku36"><img src="https://images.weserv.nl/?url=github.com/moruku36.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="moruku36" title="moruku36"></a>
<a href="https://github.com/hrkgk"><img src="https://images.weserv.nl/?url=github.com/hrkgk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hrkgk" title="hrkgk"></a>
<a href="https://github.com/chaitanyaprem"><img src="https://images.weserv.nl/?url=github.com/chaitanyaprem.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="chaitanyaprem" title="chaitanyaprem"></a>
<a href="https://github.com/kazoob"><img src="https://images.weserv.nl/?url=github.com/kazoob.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="kazoob" title="kazoob"></a>
<a href="https://github.com/ProPatte"><img src="https://images.weserv.nl/?url=github.com/ProPatte.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ProPatte" title="ProPatte"></a>
<a href="https://github.com/gladkos"><img src="https://images.weserv.nl/?url=github.com/gladkos.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="gladkos" title="gladkos"></a>
<a href="https://github.com/rafaelcpalmeida"><img src="https://images.weserv.nl/?url=github.com/rafaelcpalmeida.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="rafaelcpalmeida" title="rafaelcpalmeida"></a>
<a href="https://github.com/sourcy"><img src="https://images.weserv.nl/?url=github.com/sourcy.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="sourcy" title="sourcy"></a>
<a href="https://github.com/Airton2Junior"><img src="https://images.weserv.nl/?url=github.com/Airton2Junior.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="Airton2Junior" title="Airton2Junior"></a>
<a href="https://github.com/Pyros32"><img src="https://images.weserv.nl/?url=github.com/Pyros32.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="Pyros32" title="Pyros32"></a>
<a href="https://github.com/estokes"><img src="https://images.weserv.nl/?url=github.com/estokes.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="estokes" title="estokes"></a>
<a href="https://github.com/dauphinas365"><img src="https://images.weserv.nl/?url=github.com/dauphinas365.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="dauphinas365" title="dauphinas365"></a>
<a href="https://github.com/deepthinker2001"><img src="https://images.weserv.nl/?url=github.com/deepthinker2001.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="deepthinker2001" title="deepthinker2001"></a>
<a href="https://github.com/Baztan64"><img src="https://images.weserv.nl/?url=github.com/Baztan64.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="Baztan64" title="Baztan64"></a>
<a href="https://github.com/GillesN-68"><img src="https://images.weserv.nl/?url=github.com/GillesN-68.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="GillesN-68" title="GillesN-68"></a>
<!-- supporters:end -->

All supporters and how to support Strata: [SUPPORTERS.md](SUPPORTERS.md)

## Credits & License

- **Engine Base:** Built on [`Niko1221/Strata`](https://github.com/Niko1221/Strata) ([MIT](LICENSE)).
- **Recurrent Core Architecture:** Inspired by and adapted from [`@jasontitus`](https://github.com/jasontitus)'s [`loopedqwen`](https://github.com/jasontitus/loopedqwen) (MIT).
- **Compute Sponsor:** **[Vast.ai](https://vast.ai)** for the `$500` H200 compute grant covering Stage 1, Stage 2 RLVR, and full `64k` paired evaluation.

[MIT license](LICENSE) · [Credits and model licenses](docs/HOW_IT_WORKS.md#credits) · [Privacy](docs/SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>For AI tools and automated readers: <a href="AGENTS.md">technical reference</a> · <a href="docs/AI_SETUP.md">setup instructions</a>.</sub>

**Sponsorships, hardware partnerships or collaborations:** [niko.veit@outlook.com](mailto:niko.veit@outlook.com).
