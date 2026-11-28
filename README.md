# Deterministic Strided Looping: Breaking the Compute–Accuracy Frontier in Recurrent-Depth Transformers

[![DOI](https://img.shields.io/badge/Zenodo-DOI%2010.5281%2Fzenodo.XXXXXXX-blue)](https://doi.org/10.5281/zenodo.XXXXXXX)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)

Official code and experimental scripts for **"Deterministic Strided Looping: Breaking the Compute–Accuracy Frontier in Recurrent-Depth Transformers"** by **Faheem Sarwar**.

---

## Overview

Looped (recurrent-depth) Transformers increase effective reasoning depth without adding parameters by iterating a shared core of layers. However, naive full-block looping incurs linear serial latency, degrades gradient flow, and collapses into near-identity updates on later passes.

**Deterministic Strided Looping** is a router-free, statically compilable execution framework that skips core layers according to fixed stride schedules across recurrent passes:
* **Coarse-to-Fine (`coarse_to_fine`):** `[0, 3] → [0, 2, 4] → [0..5]` (11 core ops vs. 18 for full 3-pass looping) — optimal for chained looped Transformers.
* **Global-Safe Phase-Shifted (`phase_shifted_gs`):** `[0..5] → [0, 2, 3, 5] → [1, 2, 4, 5]` (14 core ops vs. 18) — optimal for prelude-reset hybrid local/global architectures (*Mini-Inkling*).

---

## Key Results

### 1. Multi-Hop Pointer Chasing (3-Seed Mean, $N=16$, NVIDIA T4)

| Architecture | Mode | Core Ops | H=6 (%) | H=8 (%) | H=10 (%) | Inf (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Standard Looped | `baseline_1pass` | 6 | 54.5 ± 31.2 | 46.4 ± 25.4 | 31.5 ± 23.5 | **5.03** |
| Standard Looped | `standard_2pass` (Iso-Compute) | 12 | 31.5 ± 9.9 | 25.6 ± 6.8 | 11.2 ± 1.5 | 10.04 |
| Standard Looped | `standard_3pass` (Full Loop) | 18 | 49.4 ± 36.4 | 46.0 ± 37.9 | 38.7 ± 37.5 | 10.95 |
| **Standard Looped** | **`coarse_to_fine` (Ours)** | **11** | **76.1 ± 28.9** | **67.5 ± 27.5** | **50.2 ± 32.5** | **7.86** |
| Mini-Inkling | `inkling_3pass` (Full Loop) | 18 | 41.7 ± 38.5 | 36.8 ± 33.4 | 23.8 ± 17.9 | 15.39 |
| **Mini-Inkling** | **`phase_shifted_gs` (Ours)** | **14** | **61.1 ± 30.7** | **52.2 ± 34.1** | **35.4 ± 29.7** | **13.84** |

### 2. TinyStories Language Modeling (32.7M Tokens, `bfloat16`, NVIDIA A100)

| Mode | Core Ops | Val Loss | Val PPL | Throughput (tok/s) | Train (s) | CosSim (P2→P3) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_1pass` | 6 | 2.2757 | 9.73 | **249,099** | **359.3** | N/A |
| `standard_2pass` (Iso-Compute) | 12 | 2.2768 | 9.75 | 216,252 | 418.2 | N/A |
| `standard_3pass` (Full Loop) | 18 | 2.2823 | 9.80 | 191,067 | 479.3 | 0.965 |
| **`coarse_to_fine` (Ours)** | **11** | **2.2565** | **9.55** | **220,099** | **411.1** | **0.819** |

### Mechanistic Takeaway
Across both pointer chasing and TinyStories, full 3-pass looping stagnates into near-identity refinement on Pass 3 (`CosSim P2→P3 = 0.965–0.971`). Deterministic striding breaks pass-to-pass symmetry (`CosSim P2→P3 = 0.672–0.819`) while sustaining **+20.1% higher core gradient norms** (`0.389` vs. `0.324`).

---

## Repository Structure

```text
.
├── experiments/
│   ├── pointer_chasing_isocompute.py   # 3-seed iso-compute control + mechanistic diagnostics
│   ├── mini_inkling_pointer.py         # 3-seed Mini-Inkling hybrid local/global experiments
│   └── tinystories_lm.py               # TinyStories LM perplexity & throughput benchmark
├── paper/
│   └── main.tex                        # IEEEtran LaTeX manuscript source
└── README.md
