# Experiment Results

[← Back to README](../README.md) · [Installation & Usage](usage.md)

Results are from the [public LoopZip preprint](https://arxiv.org/html/2611.22728v1). The preprint uses average visual-token pruning over the model's layer calls. Avg. is the mean benchmark score. Rel. Avg. is the mean per-benchmark score relative to the uncompressed model.

## Accuracy

![LoopVL-1B performance under pruning and typical inference efficiency gains](assets/results.png)

| Model | Pruning | LoopZip Avg. | LoopZip Rel. Avg. | Best baseline Rel. Avg. |
| :--- | ---: | ---: | ---: | ---: |
| LoopVL-1B | 50% | 59.02 | **97.16%** | 94.62% |
| LoopVL-1B | 75% | 55.95 | **92.07%** | 87.61% |
| LoopVL-1B | 87.5% | 51.09 | **83.89%** | 80.06% |
| SenseNova-Loop-9B-Preview | 50% | 67.65 | **96.02%** | 93.98% |

## Full 50% pruning comparison

All scores are percentages. Vanilla is the uncompressed reference.

### LoopVL-1B

| Method | MMStar | RealWorldQA | VMCBench | AI2D | ChartQA | HRBench4K | POPE | HallusionBench | MMMU-Pro | MathVision | LogicVista | Avg. | Rel. Avg. |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vanilla | 63.13 | 70.85 | 70.50 | 75.78 | 74.60 | 56.50 | 90.84 | 44.41 | 38.32 | 38.22 | 43.18 | 60.58 | 100.00% |
| FastV | 53.00 | 59.87 | 66.00 | 69.95 | 45.16 | 51.25 | 85.80 | 38.65 | 35.03 | 34.51 | 38.26 | 52.50 | 87.04% |
| SparseVLM | 54.60 | 58.69 | 65.30 | 70.01 | 48.48 | 51.62 | 85.69 | 38.45 | 35.90 | 34.41 | 37.81 | 52.81 | 87.53% |
| CDPruner | 56.07 | 67.06 | 68.20 | 73.41 | 49.04 | 52.62 | 89.56 | 38.86 | 35.49 | 32.43 | 37.14 | 54.53 | 89.59% |
| VisionZip | 59.40 | 68.37 | 68.20 | 73.51 | 60.20 | 57.00 | 90.78 | 43.54 | 37.17 | 36.15 | 36.02 | 57.30 | 94.44% |
| VisionTrim | 56.67 | 64.58 | 65.90 | 72.99 | 55.60 | 54.75 | 89.30 | 40.77 | 36.53 | 34.01 | 36.47 | 55.23 | 91.00% |
| IVC-Prune | 56.73 | 61.44 | 64.20 | 70.60 | 47.52 | 54.25 | 88.86 | 38.12 | 35.49 | 34.47 | 36.47 | 53.47 | 88.31% |
| V2Drop | 53.73 | 65.88 | 67.50 | 71.41 | 56.52 | 55.62 | 88.74 | 41.45 | 33.47 | 32.89 | 39.37 | 55.14 | 90.72% |
| RESTORE | 58.60 | 68.10 | 66.90 | 73.12 | 65.24 | 56.88 | 90.12 | 41.87 | 36.59 | 36.68 | 37.58 | 57.43 | 94.58% |
| QViD | 57.67 | 64.58 | 66.80 | 71.28 | 65.72 | 59.88 | 89.96 | 44.08 | 35.95 | 35.82 | 38.70 | 57.31 | 94.62% |
| **LoopZip** | **59.73** | **69.28** | **70.20** | **74.77** | **69.92** | **57.62** | **90.80** | **43.64** | **36.99** | **36.48** | **39.82** | **59.02** | **97.16%** |

### SenseNova-Loop-9B-Preview

| Method | MMStar | RealWorldQA | VMCBench | AI2D | ChartQA | HRBench4K | POPE | HallusionBench | MMMU-Pro | MathVision | LogicVista | Avg. | Rel. Avg. |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vanilla | 70.60 | 72.42 | 84.50 | 86.24 | 85.16 | 77.00 | 87.56 | 58.28 | 47.98 | 40.79 | 61.74 | 70.21 | 100.00% |
| FastV | 58.00 | 69.15 | 74.70 | 77.59 | 56.24 | 76.38 | 85.46 | 51.45 | 39.02 | 34.44 | 37.36 | 59.98 | 84.85% |
| SparseVLM | 62.07 | 71.24 | 79.70 | 81.02 | 74.56 | 78.12 | 87.83 | 56.39 | 41.39 | 35.20 | 41.16 | 64.43 | 90.90% |
| CDPruner | 59.67 | 64.97 | 78.90 | 80.86 | 70.32 | 76.50 | 87.40 | 52.22 | 41.10 | 34.97 | 42.95 | 62.71 | 88.52% |
| VisionZip | 59.33 | 66.27 | 75.30 | 78.27 | 65.08 | 74.50 | 85.88 | 50.62 | 39.65 | 35.16 | 41.39 | 61.04 | 86.31% |
| VisionTrim | 58.13 | 67.45 | 78.30 | 79.86 | 71.64 | 75.50 | 86.24 | 53.95 | 40.69 | 35.03 | 44.52 | 62.85 | 88.80% |
| IVC-Prune | 60.13 | 71.63 | 79.30 | 79.86 | 63.76 | 75.50 | 87.27 | 52.56 | 42.72 | 34.38 | 42.51 | 62.69 | 88.68% |
| V2Drop | 62.73 | 70.85 | 80.00 | 81.57 | 79.72 | 76.38 | 88.11 | 54.80 | 43.06 | 38.09 | 44.07 | 65.40 | 92.54% |
| RESTORE | 65.47 | 71.50 | 80.20 | 81.93 | 80.80 | 77.12 | 87.93 | 57.36 | 44.34 | 37.30 | 46.09 | 66.37 | 93.98% |
| QViD | 62.13 | 70.33 | 78.30 | 79.44 | 70.52 | 76.25 | 87.49 | 54.15 | 41.68 | 35.56 | 44.07 | 63.63 | 90.00% |
| **LoopZip** | **66.33** | **71.50** | **80.90** | **83.13** | **83.28** | **78.25** | **87.46** | **58.23** | **45.61** | **38.68** | **50.78** | **67.65** | **96.02%** |

## Inference efficiency

LoopVL-1B at 87.5% average pruning with 8,192 initial visual tokens and a 32-token output on NVIDIA H20 96GB GPUs. Each result compares with Vanilla in the same framework.

| Framework | End-to-end speedup | Peak GPU memory | Peak memory reduction |
| :--- | ---: | ---: | ---: |
| Hugging Face Transformers | 2.01× | 3.94 GiB | 58.98% |
| vLLM | 2.47× | 4.02 GiB | 58.41% |
| SGLang | 2.02× | 4.02 GiB | 58.36% |

![Prefill, decoding, end-to-end latency, and memory for each inference framework](assets/efficiency.png)

## Component ablation

LoopVL-1B at 87.5% average pruning. Avg. (3) averages MMStar and MMMU-Pro accuracy and POPE F1.

| Variant | MMStar | MMMU-Pro | POPE | Avg. (3) |
| :--- | ---: | ---: | ---: | ---: |
| Full LoopZip | 51.00 | 31.62 | 86.98 | **56.53** |
| Visual Aggregation Only | 50.27 | 30.12 | 86.61 | 55.67 |
| w/o Visual Aggregation | 40.80 | 30.40 | 78.08 | 49.76 |
| w/o Cross-Invocation Selection | 48.33 | 31.21 | 86.79 | 55.45 |
| w/o Joint Fitting | 47.93 | 30.81 | 86.76 | 55.17 |
| w/o Value Correction | 48.00 | 31.21 | 86.61 | 55.28 |

## Observation count

Scores are percentages. Compression and prefill times are in milliseconds.

| Observed calls | MMStar | MMMU-Pro | POPE | Avg. (3) | Compression (ms) | Prefill (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 48.27 | 31.27 | 86.65 | 55.40 | 31.10 | 209.66 |
| 2 | 51.00 | 31.62 | 86.98 | **56.53** | 42.05 | 219.43 |
| 3 | 47.07 | 30.75 | 86.34 | 54.72 | 55.47 | 235.09 |
| 4 | 47.07 | 31.27 | 86.23 | 54.85 | 68.64 | 251.16 |
| 5 | 47.20 | 31.85 | 86.41 | 55.15 | 81.40 | 257.71 |
| 6 | 47.20 | 31.79 | 87.10 | 55.36 | 95.67 | 272.66 |
