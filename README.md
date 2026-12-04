<div align="center">

<h1>⚡ LoopZip</h1>

<h3>Visual Token Compression for Efficient Looped Vision-Language Models</h3>

<p>
  <strong>Weizhong Huang</strong> · <strong>Zhicheng Liu</strong> · <strong>Yan Zhang</strong> · <strong>Fei Chao</strong> · <strong>Xiawu Zheng</strong> · <strong>Liujuan Cao</strong><br>
  <sub>Xiamen University</sub>
</p>

<p>
  <a href="https://arxiv.org/abs/2611.22728"><img src="https://img.shields.io/badge/arXiv-2611.22728-B31B1B?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://arxiv.org/pdf/2611.22728"><img src="https://img.shields.io/badge/Paper-PDF-473dcd?style=flat-square&logo=adobeacrobatreader&logoColor=white" alt="Paper PDF"></a>
  <a href="https://mac-automl.github.io/LoopZip/"><img src="https://img.shields.io/badge/Project-Page-6d28d9?style=flat-square&logo=githubpages&logoColor=white" alt="Project Page"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-1d7a61?style=flat-square" alt="Apache 2.0 License"></a>
  <img src="https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/Backends-Transformers%20%7C%20vLLM%20%7C%20SGLang-1e1b4b?style=flat-square" alt="Backends">
</p>

<p>
  <a href="#-method">Method</a> ·
  <a href="#-key-results">Results</a> ·
  <a href="#-quick-start">Quick Start</a> ·
  <a href="#-documentation">Docs</a> ·
  <a href="#-citation">Citation</a>
</p>

<img src="docs/assets/visual-token-mosaic.webp" alt="Minimalist 5x5 grid of matte visual patch tiles sending hairline threads through two frosted-glass observation planes into a compact row of retained visual tokens." width="760">

</div>

---

> [!TIP]
> **LoopZip** is a **training-free** visual token compression method for looped vision-language models. It builds a compact visual candidate pool, uses two calls of the shared attention layer to select a consistent token set, and jointly fits a value correction `ΔV` before shortening the visual sequence for all remaining loops.

| 🎯 Accuracy Retention | 🚀 End-to-End Speedup | 💾 Peak GPU Memory Saved |
| :---: | :---: | :---: |
| **97.16%** *(LoopVL-1B, 50% pruning)* | **2.47×** *(vLLM, 87.5% pruning)* | **58.98%** *(HF Transformers, 3.94 GiB)* |

---

## 🔬 Method

<p align="center">
  <img src="docs/assets/method.png" alt="Paper Figure: LoopZip aggregates visual patches, selects tokens from two shared-layer calls, and jointly updates retained visual values" width="860">
</p>

| 1 · Visual Aggregation | 2 · Cross-Invocation Selection | 3 · Joint Value Correction |
| :--- | :--- | :--- |
| Retains salient patches and merges redundant visual patches into a compact candidate pool. | Averages instruction attention across the first two calls of the shared layer to select one shared token set. | Fits a single value update `ΔV` to both original layer outputs, applies it at call 2, and shortens later loops. |

---

## 📊 Key Results

<p align="center">
  <img src="docs/assets/results.png" alt="Paper Figure: LoopVL-1B performance retention under 50%, 75%, and 87.5% pruning and typical inference efficiency gains" width="520">
</p>

### Accuracy Summary (Avg. across 11 Benchmarks)

**Avg.** is the unweighted mean across 11 benchmarks; **Rel. Avg.** averages each score relative to Vanilla. For per-benchmark tables and ablations, see [`docs/results.md`](docs/results.md).

| Model | Pruning Ratio | LoopZip Avg. | **LoopZip Rel. Avg.** | Best Baseline Rel. Avg. | Gain |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **LoopVL-1B** | 50% | 59.02 | **97.16%** | 94.62% | **`+2.54%`** |
| **LoopVL-1B** | 75% | 55.95 | **92.07%** | 87.61% | **`+4.46%`** |
| **LoopVL-1B** | 87.5% | 51.09 | **83.89%** | 80.06% | **`+3.83%`** |
| **SenseNova-Loop-9B-Preview** | 50% | 67.65 | **96.02%** | 93.98% | **`+2.04%`** |

### Inference Efficiency (LoopVL-1B @ 87.5% Pruning, 8,192 Tokens, H20 GPU)

<p align="center">
  <img src="docs/assets/efficiency.png" alt="Paper Figure: Prefill, decode, end-to-end latency, and peak GPU memory across Hugging Face Transformers, vLLM, and SGLang" width="860">
</p>

| Framework | End-to-End Speedup | Peak GPU Memory | Peak Memory Saved |
| :--- | ---: | ---: | ---: |
| **Hugging Face Transformers** | **2.01×** | **3.94 GiB** | **58.98%** |
| **vLLM** | **2.47×** | 4.02 GiB | 58.41% |
| **SGLang** | **2.02×** | 4.02 GiB | 58.36% |

---

## 🚀 Quick Start

> [!NOTE]
> Use **Python 3.11 or 3.12** with a PyTorch / torchvision pair matching your CUDA environment. See [`docs/usage.md`](docs/usage.md) for backend-specific setup (`vLLM`, `SGLang`) and dataset evaluation commands.

```bash
git clone https://github.com/MAC-AutoML/LoopZip.git
cd LoopZip
python -m pip install -e '.[transformers,prepare]'
hf download TierFlow/LoopVL --local-dir models/loopvl

loopzip predict --model loopvl --snapshot models/loopvl \
  --image path/to/image.png --prompt 'What is shown?' \
  --pruning-ratio 0.875 --max-new-tokens 32
```

### Supported Models & Backends

| Model | Hugging Face Transformers | vLLM | SGLang |
| :--- | :---: | :---: | :---: |
| **LoopVL-1B** | ✅ | ✅ | ✅ |
| **SenseNova-Loop-9B-Preview** | ✅ | — | — |

---

## 📚 Documentation & Tests

| Resource | Description |
| :--- | :--- |
| [`docs/usage.md`](docs/usage.md) | Installation per backend (`transformers`, `vLLM`, `SGLang`), dataset prep, and evaluation CLI |
| [`docs/results.md`](docs/results.md) | Per-benchmark 11-dataset tables, component ablation, and observation count analysis |
| [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) | Bundled model components and scoring helper notices |

<details>
<summary>📁 Repository Structure &amp; CPU Unit Tests</summary>

```text
LoopZip/
├── docs/                  # Usage guide, full results, and paper figures
├── licenses/              # Upstream notices (Penguin-VL, VLMEvalKit)
├── loopzip/
│   ├── algorithm.py       # Cross-invocation token selection & joint value correction
│   ├── aggregation.py     # Visual candidate pool construction
│   ├── backends/          # Native Transformers, vLLM, and SGLang serving plugins
│   ├── benchmarks/        # 11-benchmark data prep, contact sheets, and evaluators
│   └── models/            # LoopVL and SenseNova adapters
└── tests/                 # Algorithm & release contract tests
```

```bash
python -m unittest discover -s tests -v
```

</details>

---

## 📝 Citation

```bibtex
@article{huang2026loopzip,
  title   = {LoopZip: Visual Token Compression for Efficient Looped Vision-Language Models},
  author  = {Huang, Weizhong and Liu, Zhicheng and Zhang, Yan and Chao, Fei and Zheng, Xiawu and Cao, Liujuan},
  journal = {arXiv preprint arXiv:2611.22728},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.22728}
}
```

## 📄 License

Released under the [Apache-2.0 License](LICENSE). See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for third-party attributions.
