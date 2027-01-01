# Iris-v2: Pure-Diagonal Multi-Slot Linear Recurrent Language Model

[![Live Genealogy Showcase](https://img.shields.io/badge/GitHub%20Pages-Iris%20Genealogy%20Tree-10b981?style=for-the-badge)](https://liu-xiaoyan97.github.io/iris-v2/)
&nbsp; **[📘 Experiment Archive: Exp 01 ~ 13](docs/README.md)**
&nbsp; · &nbsp; **[🤗 HF Checkpoints: 15/15 Verified Branches](https://huggingface.co/Xiaoyan97/iris-v2)**

**Iris-v2** is a 100% Iris-native pure-diagonal multi-slot linear recurrent language model architecture engineered from first principles — with official 0.25B champion **`Iris-1C-v8` Plan A (`architecture-v8-stage-3-plana-s2d4-34l`, Gen 9, branch `v8` @ `ce0a242`, `--no-ff` merged into `main` @ `8f368a5`, 34L `taper=0.60`, `150.18M`, `+0.71M / +0.48%` vs `v7`, strict `1x LR = 2e-3`)** achieving **`88.11` WikiText-2 word-PPL** (first Iris `< 90` PPL; `-2.03` vs `v7 90.14`, `-26.95 / -23.4%` vs 36L RWKV-7 `115.06`; `53/62` docs vs `v7`), **`34.79` SlimPajama Full Val token-PPL** (first `< 35`; `-0.74` vs `v7 35.54`, `1,564/2,000` windows), **`435.99` OpenAI LAMBADA PPL (`14.92%`)** (`-26.33` PPL & `+47` stories, `McNemar z=+2.58` vs `v7`; runner-up **Plan B `architecture-v8-stage-3-planb-s2d5-34l`** sets all-time #1 LAMBADA **`418.51` PPL / `15.04%`**, first `> 15%` & `< 420` PPL), **`7.20` OpenSLM $\text{Int Index}_{\text{no-AM}}$ (`acc_norm`, #1 of 16; `ARC-Easy 33.25%` #1)** & `5.90` (`acc`), **`4.0917` 4K extrapolation** (first `< 4.10`), **`87.82%` real-doc overwrite (`+4.6536`, #1 of 16)**, and constant $O(1)$ inference state with **`21/21` zero-spill SM80 Triton kernels (`0B register spills / 0 PTX .local`)**.

> **🏆 Gen 9 `Iris-1C-v8` 0.25B Coronation Completed (`v8` @ `ce0a242`, `--no-ff` into `main` @ `8f368a5`)**:
> Following `40/40` strict `1x LR` 12L/57.7M ablations (`S2D_4` **`394.88`** & `S2D_5` **`395.03`**, first `< 395` PPL vs `v7` base `407.58`) and Gate 3A `VERIFIER-PASS` (`23/23` tests PASS, `0.000e+00` FP32 parity vs `v7`, `21/21` kernels `0B spills / 0 PTX .local`), both 34L/0.25B finalists finished full six-benchmark + DeepMRI + strict BF16 OpenSLM evaluation and HF pure-weight archival (`15/15` verified branches, zero `training_state`, remote checkpoints pruned). **Plan A (`S2D_4`: `S2C_8 + ec_bus`)** wins 6 of 8 coronation axes to become the official Gen 9 champion (`Exp 13`), while **Plan B (`S2D_5`: `S2C_8 + Leaky-SiLU`)** takes elite runner-up and all-time LAMBADA #1 (`418.51` PPL / `15.04%`).

> **🌐 Interactive Project Showcase (GitHub Pages)**:
> Open **[https://liu-xiaoyan97.github.io/iris-v2/](https://liu-xiaoyan97.github.io/iris-v2/)** to explore the complete interactive **Iris Experiment Genealogy Tree (Gen 0 → Gen 9 / Iris-1C-v8)** — every promoted milestone, every falsified hypothesis, unified 16-model OpenSLM scores, and direct links to every experiment report (`Exp 01`–`Exp 13`).

---

## Core Architectural First Principles

1. **100% Pure Iris-Native (Diagonal Multi-Slot Recurrence)**: Strictly per-slot scalar linear recurrence $S_{t,m} = a_{t,m} S_{t-1,m} + w_{t,m} v_t$ — **no Attention, no RWKV 1-step token-shift, no 2D Householder/DeltaNet matrix erasure, no extra `key_ema` state**.
2. **Strict Read-Before-Write (`read_before_write=True`)**: Time-step $t$ strictly reads $S_{t-1}$ before writing $v_t$ (on both the 64-slot scan and the short-head 1-slot DC scan), guaranteeing zero future leakage and exact parity with `use_cache=True` streaming inference.
3. **Strict Decoupled Content & History Pathways**: Independent `out_proj(F.silu(ctx))` and `history_proj(...)` output projections with independent learnable residual stream scalars (`res_xm`, `res_xf`, `res_hist`, `res_out`, `res_ffn`; `+170` scalars at 34L), state-coordinated content gating (`v7`+), and cross-layer control / `ec` cumulative buses (`v8`).
4. **Stable `CausalSplitProjection` Contract**: Strictly preserves the 3-tensor return contract `(read_gate, write_gate, time_decay)` and consistent module naming with 100% backward compatibility across `v3 / v4 / v5 / v6 / v7 / v8` (all opt-in flags default to `False`).

---

## 0.25B Matched-Budget 16-Model Six-Benchmark + OpenSLM Leaderboard (`~148–151M` · `seed=2027`)

> WikiText-2, SlimPajama Full Val (2,000w), and OpenAI LAMBADA (5,153 stories) are evaluated in **FP32**; `HellaSwag`, `ARC-Easy`, `ARC-Challenge`, and `PIQA` are evaluated under unified **`lm_eval` 0-shot (`bfloat16`, `batch_size=32`)** with **OpenSLM $\text{Int Index}_{\text{no-AM}}$ (`acc_norm` & `acc`)** computed on unrounded floats via $(4H + 2E + 2C + 6P - 500) / 9$. `ARC-Easy` and `ARC-Challenge` are always reported in separate columns.

| Model | Params | Last-20 | Slim Val ↓ | **WikiText-2 ↓** | **LAMBADA `acc ↑ / ppl ↓`** | HS (`norm`) | ARC-E (`norm`) | ARC-C (`norm`) | PIQA (`norm`) | **OpenSLM `IntIdx` (`norm`) ↑** | `IntIdx` (`acc`) | Report |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Iris SR (`decay-aligned`, 21L) | `147.23M` | `4.2116` | — | `181.60` | — | — | — | — | — | — | — | [Exp 01](docs/exp-01-iris-v2-baseline.md) |
| **Gen 1: Iris-v2** (`e06890b`, 26L) | `149.16M` | `4.1455` | — | `162.68` | `1.80% / 5706.80` | `25.90%` | `32.20%` | `21.50%` | `56.04%` | `5.25` | `5.44` | [Exp 01](docs/exp-01-iris-v2-baseline.md) |
| **Gen 2: Iris-1C** (`52911d1`, 26L) | `148.54M` | `4.1420` | `58.71` | `158.41` | `3.12% / 3955.22` | `26.50%` | `31.90%` | `21.84%` | `55.39%` | `5.09` | `5.08` | [Exp 02](docs/exp-02-iris-1c-multislot.md) |
| **Gen 3: Iris-1C-v2** (`15fec1c`, 26L) | `148.59M` | `3.9396` | `46.87` | `125.12` | `5.71% / 2159.88` | `26.97%` | `32.15%` | `20.82%` | `56.47%` | `5.85` | `6.19` | [Exp 03](docs/exp-03-iris-1c-v2-decoupled.md) |
| **RWKV-7 `native`** (36L 2D matrix) | `149.95M` | `3.8647` | — | `115.06` | `10.44% / 772.73` | `26.73%` | `32.37%` | `21.33%` | `56.53%` | `5.94` | `5.21` | [Exp 01](docs/exp-01-iris-v2-baseline.md) |
| **Gen 4: Iris-1C-v3 P1** (`6d91fd2`, 26L) | `147.84M` | `3.8117` | `41.16` | `106.64` | `11.72% / 691.13` | `27.13%` | `32.37%` | `21.84%` | `55.98%` | `5.87` | `6.22` | [Exp 05](docs/exp-05-iris-1c-v3-dual-plan.md) |
| **Gen 4: Iris-1C-v3 P2** (`6d91fd2`, 34L) | `148.66M` | `3.8028` | `40.75` | `105.16` | `12.81% / 618.81` | `27.03%` | `31.99%` | `21.16%` | `56.37%` | `5.84` | `5.86` | [Exp 05](docs/exp-05-iris-1c-v3-dual-plan.md) |
| **Gen 5: Iris-1C-v4 P1** (`b44a167`, 26L) | `147.91M` | `3.7466` | `38.49` | `99.13` | `12.79% / 572.61` | `26.81%` | `32.66%` | `21.84%` | `56.80%` | `6.34` | `5.98` | [Exp 08](docs/exp-08-iris-1c-v4-025b-breakthrough.md) |
| **Gen 5: Iris-1C-v4 P2** (`b44a167`, 34L) | `148.76M` | `3.7369` | `38.17` | `97.89` | `13.35% / 511.11` | `26.82%` | `32.07%` | `21.76%` | `57.51%` | `6.66` | `6.07` | [Exp 08](docs/exp-08-iris-1c-v4-025b-breakthrough.md) |
| **Gen 6: Iris-1C-v5 Plan B** (`S2_15`, 34L) | `149.14M` | `3.7246` | `37.67` | `96.58` | `13.45% / 549.01` | `27.14%` | `33.00%` | **`22.53%`** | `56.80%` | `6.71` | `5.98` | [Exp 09](docs/exp-09-iris-1c-v5-025b.md) |
| **Gen 6: Iris-1C-v5 Plan A** (`S2_12`, 34L) | `149.17M` | `3.7267` | `37.81` | `96.39` | `14.46% / 513.68` | `27.08%` | `32.62%` | `22.44%` | `56.20%` | `6.18` | `6.05` | [Exp 09](docs/exp-09-iris-1c-v5-025b.md) |
| **Gen 7: `v6-init100`** (`x=1.0`, `6e26fe5`) | `149.17M` | `3.6969` | `36.62` | `93.09` | `14.73% / 499.42` | **`27.17%` 🏆** | `32.20%` | `21.84%` | `56.75%` | `6.36` | `6.05` | [Exp 10](docs/exp-10-iris-1c-v6-025b.md) |
| **Gen 7: `Iris-1C-v6`** (`v6-init965`, `6e26fe5`) | `149.17M` | `3.6895` | `36.35` | `92.19` | `14.22% / 512.52` | `26.77%` | `32.49%` | `21.76%` | `57.78%` | `6.92` | `5.24` | [Exp 10](docs/exp-10-iris-1c-v6-025b.md) |
| **Gen 8: `v7 Plan B`** (`S2_1`, `v7` @ `55d5168`, 34L) | `151.13M` | `3.6736` | `35.75` | `90.82` | `14.17% / 479.19` | `27.13%` | `31.90%` | **`22.53%`** | `56.58%` | `6.32` | `5.63` | [Exp 12](docs/exp-12-iris-1c-v7-025b.md) |
| **Gen 8: `Iris-1C-v7` Plan A** (`S2_8`, `v7` @ `55d5168`, 34L) | `149.47M` | `3.6681` | `35.54` | `90.14` | `14.01% / 462.32` | `27.02%` | `31.78%` | `22.35%` | **`57.94%` 🏆** | `7.11` | **`6.44` 🏆** | [Exp 12](docs/exp-12-iris-1c-v7-025b.md) |
| **🥈 Gen 9: `v8 Plan B`** (`S2D_5`, `v8` @ `ce0a242`, 34L) | `150.05M` | `3.6549` | `35.11` | `88.70` | **`15.04%` 🏆 / `418.51` 🏆** | `27.08%` | `32.53%` | `21.50%` | `56.69%` | `6.28` | `5.60` | [Exp 13](docs/exp-13-iris-1c-v8-025b.md) |
| **👑 Gen 9: `Iris-1C-v8` Plan A** (`S2D_4`, `v8` @ `ce0a242`, 34L) | **`150.18M`** | **`3.6474` 🏆** | **`34.79` 🏆** | **`88.11` 🏆** | `14.92% / 435.99` | `26.86%` | **`33.25%` 🏆** | `21.76%` | `57.89%` | **`7.20` 🏆** | `5.90` | [Exp 13](docs/exp-13-iris-1c-v8-025b.md) |

> 历史常识评测中，8819 的 6 个模型实际加载为 FP32，8818 的 6 个模型（含 `v6-init965`）为 BF16；`v7 Plan A / B` 与 `v8 Plan A / B` 为统一严格 `torch.bfloat16` 评测。精度核验见[归档 Exp 11](docs/archive/2026-12-27-v6-lr-bisection-void/exp-11-v6-tuning-and-scaling.md)（旧调优记录已作废，仅历史存档）。

> 旧 Exp 11（v6 12L/34L 峰值 LR 二分调优与 1B/3B 放大）已按 2026-12-27 用户指令**作废归档**，不参与当前决策；见[归档说明](docs/archive/2026-12-27-v6-lr-bisection-void/VOID.md)与当前[交接文档](docs/HANDOFF-v6-tuning-and-scaling.md)。

---

## Branch Topology

This repository maintains **4 clean per-generation branches**:

- **`main`**: Always holds the latest Verifier-passed version + GitHub Pages (`docs/index.html`).
- **`v6`** (`3133499`): Locked `Iris-1C-v6` (`e905c22`) code snapshot + `v6` 10B LR tuning & scaling handoff ([`docs/HANDOFF-v6-tuning-and-scaling.md`](docs/HANDOFF-v6-tuning-and-scaling.md)).
- **`v7`** (`55d5168`, merged `--no-ff` into `main` at `14ad2df`): Finalized `Iris-1C-v7` (Gen 8) code & tests (`tests/test_iris_v7.py`).
- **`v8`** (`ce0a242`, merged `--no-ff` into `main` at `8f368a5`): Finalized `Iris-1C-v8` (Gen 9) official champion code & tests (`tests/test_iris_v8.py`).

---

## Documentation, HF Archive & Code Map

- **Interactive Genealogy Tree (`Gen 0 → Gen 9 / Iris-1C-v8`)**: [https://liu-xiaoyan97.github.io/iris-v2/](https://liu-xiaoyan97.github.io/iris-v2/) (`docs/index.html`)
- **Full Experiment Archive & Bottleneck Matrix (`B1–B36`)**: [docs/README.md](docs/README.md) · Latest 0.25B report: [Exp 13: Iris-1C-v8](docs/exp-13-iris-1c-v8-025b.md)
- **Hugging Face Pure-Weight Checkpoints (`15/15` independent branches, zero `training_state`, LFS SHA256 verified)**: [Xiaoyan97/iris-v2](https://huggingface.co/Xiaoyan97/iris-v2) · Manifest: [`runs/arch-hf-archive/MANIFEST.json`](runs/arch-hf-archive/MANIFEST.json)
- **Model & Zero-Spill SM80 Triton Kernels (`v6` + `v7` + `v8` `ce0a242`)**: [`models/modeling_iris.py`](models/modeling_iris.py), [`models/utils/causalKernelMixer.py`](models/utils/causalKernelMixer.py), [`models/utils/denseSwiGLU.py`](models/utils/denseSwiGLU.py)
- **Verification Test Suites (`23/23` PASS)**: [`tests/test_iris_v7.py`](tests/test_iris_v7.py) (13 tests), [`tests/test_iris_v8.py`](tests/test_iris_v8.py) (10 tests)
- **Training, Batched Muon & FP32 Evaluation (`--wiki-samples`, `--slim`, `--lambada`)**: [`train.py`](train.py), [`evaluate.py`](evaluate.py), [`evaluation/protocol.json`](evaluation/protocol.json), [`training/muon.py`](training/muon.py), [`training/core.py`](training/core.py)
- **交接文档**: [`docs/HANDOFF-v6-tuning-and-scaling.md`](docs/HANDOFF-v6-tuning-and-scaling.md)（μP `d_model=128 × 1B token × 7` 次 LR 快筛；旧 12L/34L 二分已作废归档）
