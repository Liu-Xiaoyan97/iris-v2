# Iris-v2: Pure-Diagonal Multi-Slot Linear Recurrent Language Model

[![Live Genealogy Showcase](https://img.shields.io/badge/GitHub%20Pages-Iris%20Genealogy%20Tree-10b981?style=for-the-badge)](https://liu-xiaoyan97.github.io/iris-v2/)
[![Docs](https://img.shields.io/badge/Experiment%20Archive-Exp%2001%20~%2010-3b82f6?style=for-the-badge)](docs/README.md)

**Iris-v2** is a 100% Iris-native pure-diagonal multi-slot linear recurrent language model architecture engineered from first principles — with official **`Iris-1C-v6` (`v6-init965`, Gen 7, 34L, `149.17M`, strict `1x LR`)** achieving **`92.19` WikiText-2 word-PPL**, **`36.35` SlimPajama Full Val token-PPL**, **`6.92` OpenSLM $\text{Int Index}_{\text{no-AM}}$ (`acc_norm`, 12-model ALL-TIME HIGH; PIQA `57.78%`)**, **`87.77%` real-doc overwrite / `96.9%` synth overwrite**, **`4.1557` 4K extrapolation**, and **`14.22%` / `512.52` OpenAI LAMBADA** (while runner-up **`v6-init100`** breaks sub-500 LAMBADA at **`14.73%` / `499.42`** and sets an all-time high **`27.17%` HellaSwag**) on `0.25B` SlimPajama tokens — **outperforming matched 36L RWKV-7 native by `-22.87` WikiText PPL (`-19.9%`), `+0.98` OpenSLM `IntIdx`, and `+3.78%`..`+4.29%` LAMBADA acc** with constant $O(1)$ inference state (`~4.5 MB` across all 34 layers) and zero-spill SM80 Triton kernels (**`57.9k–60.4k tok/s`**, **`46.41 GiB`** peak at `mb=32`, `recompute=0`, `72.0 / 69.1 min` full 0.25B run on a single A800).

> **🌐 Interactive Project Showcase (GitHub Pages)**:
> Open **[https://liu-xiaoyan97.github.io/iris-v2/](https://liu-xiaoyan97.github.io/iris-v2/)** to explore the complete interactive **Iris Experiment Genealogy Tree (Gen 0 → Gen 7 / Iris-1C-v6)** — every promoted milestone, every falsified hypothesis, unified 12-model OpenSLM scores, and direct links to every experiment report (`Exp 01`–`Exp 10`).

---

## Core Architectural First Principles

1. **100% Pure Iris-Native (Diagonal Multi-Slot Recurrence)**: Strictly per-slot scalar linear recurrence $S_{t,m} = a_{t,m} S_{t-1,m} + w_{t,m} v_t$ — **no Attention, no RWKV 1-step token-shift, no 2D Householder/DeltaNet matrix erasure, no extra `key_ema` state**.
2. **Strict Read-Before-Write (`read_before_write=True`)**: Time-step $t$ strictly reads $S_{t-1}$ before writing $v_t$ (on both the 64-slot scan and the short-head 1-slot DC scan), guaranteeing zero future leakage and exact parity with `use_cache=True` streaming inference.
3. **Strict Decoupled Content & History Pathways**: Independent `out_proj(F.silu(ctx))` and `history_proj(...)` output projections with independent learnable residual stream scalars (`res_xm`, `res_xf`, `res_hist`, `res_out`, `res_ffn`; `+170` scalars at 34L).
4. **Stable `CausalSplitProjection` Contract**: Strictly preserves the 3-tensor return contract `(read_gate, write_gate, time_decay)` and consistent module naming with 100% backward compatibility across `v3 / v4 / v5 / v6`.

---

## 0.25B Matched-Budget 12-Model Six-Benchmark Leaderboard (`~148–149M` · `seed=2027`)

> WikiText-2, SlimPajama Full Val (2,000w), and OpenAI LAMBADA (5,153 stories) are evaluated in **FP32**; `HellaSwag`, `ARC-Easy`, `ARC-Challenge`, and `PIQA` are evaluated under unified **`lm_eval` 0-shot (`bfloat16`, `batch_size=32`)** with **OpenSLM $\text{Int Index}_{\text{no-AM}}$ (`acc_norm`)** computed on unrounded floats via $(4H + 2E + 2C + 6P - 500) / 9$.

| Model | Params | Slim Val ↓ | **WikiText-2 ↓** | **LAMBADA `acc ↑ / ppl ↓`** | HS (`norm`) | ARC-E (`norm`) | ARC-C (`norm`) | PIQA (`norm`) | **OpenSLM `IntIdx` ↑** | Report |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Iris SR (`decay-aligned`, 21L) | `147.23M` | — | `181.60` | — | — | — | — | — | — | [Exp 01](docs/exp-01-iris-v2-baseline.md) |
| **Gen 1: Iris-v2** (`e06890b`, 26L) | `149.16M` | — | `162.68` | `1.80% / 5706.8` | `25.90%` | `32.20%` | `21.50%` | `56.04%` | `5.25` | [Exp 01](docs/exp-01-iris-v2-baseline.md) |
| **Gen 2: Iris-1C** (`52911d1`, 26L) | `148.54M` | `58.71` | `158.41` | `3.12% / 3955.2` | `26.50%` | `31.90%` | `21.84%` | `55.39%` | `5.09` | [Exp 02](docs/exp-02-iris-1c-multislot.md) |
| **Gen 3: Iris-1C-v2** (`15fec1c`, 26L) | `148.59M` | `46.87` | `125.12` | `5.71% / 2159.9` | `26.97%` | `32.15%` | `20.82%` | `56.47%` | `5.85` | [Exp 03](docs/exp-03-iris-1c-v2-decoupled.md) |
| **RWKV-7 `native`** (36L 2D matrix) | `149.95M` | — | `115.06` | `10.44% / 772.7` | `26.73%` | `32.37%` | `21.33%` | `56.53%` | `5.94` | [Exp 01](docs/exp-01-iris-v2-baseline.md) |
| **Gen 4: Iris-1C-v3 P1** (`6d91fd2`, 26L) | `147.84M` | `41.16` | `106.64` | `11.72% / 691.1` | `27.13%` | `32.37%` | `21.84%` | `55.98%` | `5.87` | [Exp 05](docs/exp-05-iris-1c-v3-dual-plan.md) |
| **Gen 4: Iris-1C-v3 P2** (`6d91fd2`, 34L) | `148.66M` | `40.75` | `105.16` | `12.81% / 618.8` | `27.03%` | `31.99%` | `21.16%` | `56.37%` | `5.84` | [Exp 05](docs/exp-05-iris-1c-v3-dual-plan.md) |
| **Gen 5: Iris-1C-v4 P1** (`b44a167`, 26L) | `147.91M` | `38.49` | `99.13` | `12.79% / 572.6` | `26.81%` | `32.66%` | `21.84%` | `56.80%` | `6.34` | [Exp 08](docs/exp-08-iris-1c-v4-025b-breakthrough.md) |
| **Gen 5: Iris-1C-v4 P2** (`b44a167`, 34L) | `148.76M` | `38.17` | `97.89` | `13.35% / 511.1` | `26.82%` | `32.07%` | `21.76%` | `57.51%` | `6.66` | [Exp 08](docs/exp-08-iris-1c-v4-025b-breakthrough.md) |
| **Gen 6: Iris-1C-v5 Plan B** (`S2_15`, 34L) | `149.14M` | `37.67` | `96.58` | `13.45% / 549.0` | `27.14%` | **`33.00%`** | **`22.53%`** | `56.80%` | `6.71` | [Exp 09](docs/exp-09-iris-1c-v5-025b.md) |
| **Gen 6: Iris-1C-v5 Plan A** (`S2_12`, 34L) | `149.17M` | `37.81` | `96.39` | `14.46% / 513.7` | `27.08%` | `32.62%` | `22.44%` | `56.20%` | `6.18` | [Exp 09](docs/exp-09-iris-1c-v5-025b.md) |
| **Gen 7: `v6-init100`** (`x=1.0`, runner-up · `60.4k / 46.4G`) | `149.17M` | `36.62` | `93.09` | **`14.73% / 499.4` 🏆** | **`27.17%` 🏆** | `32.20%` | `21.84%` | `56.75%` | `6.36` | [Exp 10](docs/exp-10-iris-1c-v6-025b.md) |
| **👑 Gen 7: `Iris-1C-v6` (`v6-init965`, `6e26fe5`, `57.9k / 46.4G`)** | **`149.17M`** | **`36.35` 🏆** | **`92.19` 🏆** | `14.22% / 512.5` | `26.77%` | `32.49%` | `21.76%` | **`57.78%` 🏆** | **`6.92` 🏆** | [Exp 10](docs/exp-10-iris-1c-v6-025b.md) |

> 历史常识评测中，8819 的 6 个模型实际加载为 FP32，8818 的 6 个模型（含 `v6-init965`）为 BF16。精度核验见[归档 Exp 11](docs/archive/2026-12-27-v6-lr-bisection-void/exp-11-v6-tuning-and-scaling.md)（旧调优记录已作废，仅历史存档）。

> 旧 Exp 11（v6 12L/34L 峰值 LR 二分调优与 1B/3B 放大）已按 2026-12-27 用户指令**作废归档**，不参与当前决策；见[归档说明](docs/archive/2026-12-27-v6-lr-bisection-void/VOID.md)与当前[交接文档](docs/HANDOFF-v6-tuning-and-scaling.md)。

---

## Documentation & Code Map

- **Interactive Genealogy Tree (`Gen 0 → Gen 7`)**: [https://liu-xiaoyan97.github.io/iris-v2/](https://liu-xiaoyan97.github.io/iris-v2/) (`docs/index.html`)
- **Full Experiment Archive & Bottleneck Matrix (`B1–B25`)**: [docs/README.md](docs/README.md) · Latest report: [Exp 10: Iris-1C-v6](docs/exp-10-iris-1c-v6-025b.md)
- **Model & Zero-Spill SM80 Triton Kernels (`cfb8590` + `6e26fe5`)**: [`models/modeling_iris.py`](models/modeling_iris.py), [`models/utils/causalKernelMixer.py`](models/utils/causalKernelMixer.py), [`models/utils/denseSwiGLU.py`](models/utils/denseSwiGLU.py)
- **Training, Batched Muon & FP32 Evaluation (`--wiki-samples`, `--slim`, `--lambada`)**: [`train.py`](train.py), [`evaluate.py`](evaluate.py), [`evaluation/protocol.json`](evaluation/protocol.json), [`training/muon.py`](training/muon.py), [`training/core.py`](training/core.py)

- 交接文档:[docs/HANDOFF-v6-tuning-and-scaling.md](docs/HANDOFF-v6-tuning-and-scaling.md)(μP d_model=128 × 1B token × 7 次 LR 快筛；旧 12L/34L 二分已作废归档)
