# Iris-v2: Pure-Diagonal Multi-Slot Linear Recurrent Language Model

[![Live Genealogy Showcase](https://img.shields.io/badge/GitHub%20Pages-Iris%20Genealogy%20Tree-10b981?style=for-the-badge)](https://liu-xiaoyan97.github.io/iris-v2/)
[![Docs](https://img.shields.io/badge/Experiment%20Archive-Exp%2001%20~%2008-3b82f6?style=for-the-badge)](docs/README.md)

**Iris-v2** is a 100% Iris-native pure-diagonal multi-slot linear recurrent language model architecture engineered from first principles — achieving **`97.89` WikiText-2 word-PPL** at `148.8M` parameters on `0.25B` SlimPajama tokens (**`-17.17 PPL` ahead of matched RWKV-7 native `115.06`**) with constant $O(1)$ inference state (`~4.5 MB` across all 34 layers) and custom zero-spill SM80 Triton SRAM kernels (`51k–58k tok/s` on a single A800).

> **🌐 Interactive Project Showcase (GitHub Pages)**:
> Open **[https://liu-xiaoyan97.github.io/iris-v2/](https://liu-xiaoyan97.github.io/iris-v2/)** to explore the complete interactive **Iris Experiment Genealogy Tree (Gen 0 → Gen 6)** — every promoted milestone, every falsified hypothesis, and direct links to every experiment report.

---

## Core Architectural First Principles

1. **100% Pure Iris-Native (Diagonal Multi-Slot Recurrence)**: Strictly per-slot scalar linear recurrence $S_{t,m} = a_{t,m} S_{t-1,m} + w_{t,m} v_t$ — **no Attention, no RWKV 1-step token-shift, no 2D Householder/DeltaNet matrix erasure**.
2. **Strict Read-Before-Write (`read_before_write=True`)**: Time-step $t$ strictly reads $S_{t-1}$ before writing $v_t$, guaranteeing zero future leakage and exact parity with `use_cache=True` streaming inference.
3. **Strict Decoupled Content & History Projections**: Independent `out_proj(F.silu(ctx))` and `history_proj(...)` output pathways.
4. **Stable `CausalSplitProjection` Contract**: Strictly preserves the 3-tensor return contract `(read_gate, write_gate, time_decay)` and consistent module naming across generations.

---

## 0.25B Matched-Budget Leaderboard (`~148M` Params · `seed=2027` · FP32 Eval)

| Model | Config | Params | Slim Full Val ↓ | **WikiText-2 `word_ppl` ↓** | vs RWKV-7 native | Report |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Iris SR (`decay-aligned`) | 21L, 1-slot, no `ln0` | `147.23M` | — | `181.60` | `+66.54` | [Exp 01](docs/exp-01-iris-v2-baseline.md) |
| **Iris-v2** (`e06890b`) | 26L, 1-slot `exp=2`, 4C SwiGLU, `ln0` | `149.16M` | — | `162.68` | `+47.62` | [Exp 01](docs/exp-01-iris-v2-baseline.md) |
| **Iris-1C** (`52911d1`) | 26L, 64-slot Softmax + `(1-w)` | `148.54M` | `58.71` | `158.41` | `+43.35` | [Exp 02](docs/exp-02-iris-1c-multislot.md) |
| **Iris-1C-v2** (`15fec1c`) | 26L, dual conv + spherical L2 + pure decay | `148.59M` | `46.87` | `125.12` | `+10.06` | [Exp 03](docs/exp-03-iris-1c-v2-decoupled.md) |
| RWKV-7 `native` | 36L, 64×64 Householder matrix state | `149.95M` | — | `115.06` | `0.00` | [Exp 01](docs/exp-01-iris-v2-baseline.md) |
| **Iris-1C-v3 P1** (`6d91fd2`) | 26L/4C, centered L2 + `beta` + `v_first` | `147.84M` | `41.16` | `106.64` | `-8.42` | [Exp 05](docs/exp-05-iris-1c-v3-dual-plan.md) |
| **Iris-1C-v3 P2** (`6d91fd2`) | 34L/8÷3C, full Mixer v3 | `148.66M` | `40.75` | `105.16` | `-9.90` | [Exp 05](docs/exp-05-iris-1c-v3-dual-plan.md) |
| **Iris-1C-v4 P1** (`b44a167`) | 26L tapered, head-stratified + fused erase (`58.0k tok/s`) | `147.91M` | `38.49` | **`99.13`** | **`-15.93`** | [Exp 08](docs/exp-08-iris-1c-v4-025b-breakthrough.md) |
| **Iris-1C-v4 P2** (`b44a167`) | 34L tapered, head-stratified + fused erase (`51.4k tok/s`) | `148.76M` | **`38.17`** | **`97.89`** | **`-17.17`** | [Exp 08](docs/exp-08-iris-1c-v4-025b-breakthrough.md) |
| **Iris-1C-v5 Plan A (`S2_12`)** | 34L tapered, bandsplit + state-aware gate + H0–3 1-slot DC + H4–7 sparse coupled erase + slot bias | `149.17M` | *Training* | *Training (8818)* | *TBD* | [Genealogy](https://liu-xiaoyan97.github.io/iris-v2/) |
| **Iris-1C-v5 Plan B (`S2_15`)** | 34L tapered, bandsplit + state-aware gate + H0–3 1-slot DC (pure, no bias/H4–7 sparse) | `149.14M` | *Training* | *Training (8819)* | *TBD* | [Genealogy](https://liu-xiaoyan97.github.io/iris-v2/) |

---

## Documentation & Code Map

- **Interactive Genealogy Tree**: [https://liu-xiaoyan97.github.io/iris-v2/](https://liu-xiaoyan97.github.io/iris-v2/) (`docs/index.html`)
- **Full Experiment Archive & Bottleneck Matrix (`B1–B15`)**: [docs/README.md](docs/README.md)
- **Model & Fused Triton Kernels**: [`models/modeling_iris.py`](models/modeling_iris.py), [`models/utils/causalKernelMixer.py`](models/utils/causalKernelMixer.py), [`models/utils/denseSwiGLU.py`](models/utils/denseSwiGLU.py)
- **Training, Batched Muon & FP32 Evaluation**: [`train.py`](train.py), [`evaluate.py`](evaluate.py), [`training/muon.py`](training/muon.py), [`training/core.py`](training/core.py)
