# Iris-v2 实验研究与架构演进总览

本目录系统归档了 `iris-v2` 从初始单槽基线（Commit `e06890b`，WikiText-2 `162.68`）演进至 **Iris-1C-v3**（`6d91fd2`，`105.16`）、**A800 全栈核融合引擎**（`5a6801c`）、**Iris-1C-v4**（`b44a167`，双方案破百 `99.13 / 97.89`）、**Iris-1C-v5**（`a571f8f` + Phase-2 `02c033c` + Phase-3 S5 `cfb8590`，`96.39 / 37.81 / 14.46%`）、**Iris-1C-v6**（Gen 7，`6e26fe5`，`92.19 / 36.35 / IntIdx 6.92`）、当前官方 0.25B 冠军 **Iris-1C-v7**（Gen 8，分支 **`v7` @ `55d5168`**，已 `--no-ff` 合入 `main` @ `14ad2df`；HF 分支 **`architecture-v7-stage-3-plana-s28-34l`**：WikiText-2 **`90.14`** / Slim Full Val **`35.54`** / OpenAI LAMBADA **`462.32` PPL (`14.01%`)** / 严格 `torch.bfloat16` OpenSLM $\text{Int Index}_{\text{no-AM}}$ **`7.11`（`acc_norm` 与 `acc_raw=6.44` 双创 14 模型历史第一，首次破 `7.0+`）** / 4K 外推 **`4.1089`** / 合成覆写 **`98.4%`**，较 `v6` 仅增 **`+0.30M` 参数**，4 个新增/扩展 Triton 核全部 **`0B spills / 0 PTX .local`**），以及已合入 `main` 的 **Gen 9 `Iris-1C-v8` Stage 3A**（分支 **`v8` @ `ce0a242`**，已 `--no-ff` 合入 `main` @ `8f368a5`：40/40 12L 消融首破 `< 395` PPL，`S2D_4 394.88 / S2D_5 395.03`，Gate 3A `VERIFIER-PASS`，`21/21` Triton 核 `0B spills / 0 PTX .local`，34L/0.25B Stage 3B 实训中）的完整实验记录、法医级机理诊断与瓶颈追溯账本。

---

## 一、项目第一性原理（不可动摇的核心契约）

所有架构迭代、内核重写与消融筛选均严格遵守以下 **4 条第一性原理**：

1. **100% Iris 原生（纯对角多槽线性递推）**：
   - 坚持每头 $M$ 槽的纯标量/纯对角线性递推（$S_t = \operatorname{diag}(a_t) S_{t-1} + w_t v_t^\top$），**不抄 RWKV 的 Householder 非对角 2D 矩阵擦除**，**不抄 RWKV 的 `1-step token-shift`**（[Exp 07](exp-07-iris-1c-v4-ablations-and-survey.md) `S2_1` 击败 `S2_3`），亦**不引入额外 `key_ema` 隐态**（[Exp 10](exp-10-iris-1c-v6-025b.md) `V6_3 / S2_9` 一票否决）。
2. **严格先读后写（`read_before_write=True`）**：
   - 时刻 $t$ 的历史读出严格定义为 $\text{states}_t = r_t^\top S_{t-1}$（仅包含严格过去 $< t$ 的信息），随后再将当前 token 写入 $S_t$；绝不与当前内容分支重复计数，默认与因果推理缓存 `use_cache=True` 完全一致。
3. **内容投影与历史投影严格解耦**：
   - 当前步内容通路 `out_proj(F.silu(ctx))` 与循环历史通路 `history_proj(hist_in)` 保持独立出口投影与独立残差缩放标量（`res_out_scale` vs `res_hist_scale`），互不挤压（[Exp 07](exp-07-iris-1c-v4-ablations-and-survey.md) `V6_merge_out_proj` `+90.6 PPL` 与 [Exp 10](exp-10-iris-1c-v6-025b.md) `S2_14` 耦合标量 `+4.18 PPL` 双重反证）。
4. **`CausalSplitProjection` 严格 3 张量输出契约与命名零破坏**：
   - [`CausalSplitProjection`](../models/utils/causalKernelMixer.py#L12394) 始终严格返回 3 个张量 `(read_gate, write_gate, time_decay)`（开启 `use_cache=True` 时返回 `((read_gate, write_gate, time_decay), next_past)`）；模型骨干全部核心命名（`we`, `norm_after_embedding`, `block`, `norm_before_lm_head`, `lm_head`, `ln1`, `ln2`, `mixer`, `ffn`, `causalconv`, `read_conv`, `kernel_proj`, `ctx_proj`, `group_norm`, `out_proj`, `history_proj`, `retention_prior` 等）跨代保持 100% 稳定，所有 `v5 / v6 / v7 / v8` opt-in 开关默认 `False / 1.0` 保持老点位级兼容。

---

## 二、统一实验口径与六榜 + OpenSLM $\text{Int Index}_{\text{no-AM}}$ 评测协议

所有 0.25B 主实验严格锁死同一套数据、种子、优化器与评测协议（参见 [`train.py`](../train.py)、[`evaluate.py`](../evaluate.py) 与 [`evaluation/protocol.json`](../evaluation/protocol.json)）：

- **训练语料与超参**：SlimPajama `data-025b`（数据前缀 SHA-256 `8be0853792c27c1c...`），共 `250,085,376` tokens，`954` 步，`effective_batch = 256`，上下文 `T = 1024`，`seed = 2027`，`CountedMuon` + Warmup-Cosine（`v6 / v7 / v8` 34L 主实验为 `peak_lr=2e-3, warmup=25`，残差标量使用 `1x LR`），训练精度 `bf16_amp`（扫描与门控全程 FP32）。
- **核心语言建模与长程理解三榜（FP32）**：
  - **WikiText-2 `word_ppl`**：`62` 篇文档、`241,335` 词、`297` 窗口、`272,031` 目标 token，严格校验分词器与数组 SHA-256。
  - **SlimPajama Full Val `token_ppl`**：`slim_eval_shards3_4.npz`，`2,000` 窗口 × `1,023` = `2,046,000` 目标 token（诊断对比中的 `Slim200` 为前 `200` 窗）。
  - **OpenAI LAMBADA `acc / word_ppl`**：官方 `lambada_test.jsonl` 全部 `5,153` 篇故事尾词预测（`6,573` 个目标 token，`max_seq_len = 225` 零截断，SHA-256 `4aa8d02cd17c719165fc8a7887fddd641f43fcafa4b1c806ca8abc31fabdb226`），FP32 前向 + `float64` `log_softmax`（已合入 [`evaluate.py`](../evaluate.py) `--lambada`）。
- **下游常识与科学推理四榜 + OpenSLM $\text{Int Index}_{\text{no-AM}}$（统一 `lm_eval` 0-shot, `dtype=bfloat16`, `batch_size=32`）**：
  - 对全部 **14 个 0.25B 模型**统一评测 `hellaswag`（chance `25%`）、`arc_easy`（`25%`）、`arc_challenge`（`25%`）、`piqa`（`50%`），所有表格严格**独立分列 `ARC-Easy` 与 `ARC-Challenge`**；
  - OpenSLM 综合智力指数（无 Arithmetic/MMLU 项故记为 `no-AM`；以 `acc_norm` 为主口径并附 `acc` 参考，均基于未舍入原始浮点精度计算）：
    $$N(s, c) = 100 \times \frac{s - c}{100 - c}, \qquad \text{Int Index}_{\text{no-AM}} = \frac{N(H, 25) + N\!\left(\frac{E + C}{2}, 25\right) + N(P, 50)}{3} = \frac{4H + 2E + 2C + 6P - 500}{9}$$

---

## 三、0.25B 全代际 14 模型六榜 + OpenSLM 总榜（Leaderboard）

| 模型版本 | Commit / Branch | 架构配置 | 参数量 | Last-20 Loss | Slim Full Val ↓ | **WikiText-2 ↓** | **OpenAI LAMBADA `acc ↑ / ppl ↓`** | HS (`norm`) | ARC-E (`norm`) | ARC-C (`norm`) | PIQA (`norm`) | **OpenSLM `IntIdx` (`norm`) ↑** | `IntIdx` (`acc`) | 详述 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Iris SR (`decay-aligned`, seed 2027) | 历史基线 | 21L, 1 槽, FFN=2720, 无 `ln0` | `147.23M` | `4.2116` | — | `181.60` | — | — | — | — | — | — | — | [Exp 01](exp-01-iris-v2-baseline.md) |
| **Gen 1: Iris-v2**（单槽重筑） | `e06890b` | 26L, 1 槽 `exp=2`, 4C=2048, `ln0` | `149.16M` | `4.1455` | — | `162.68` | `1.80% / 5706.80` | `25.90%` | `32.20%` | `21.50%` | `56.04%` | `5.25` | `5.44` | [Exp 01](exp-01-iris-v2-baseline.md) |
| **Gen 2: Iris-1C**（64 槽首版） | `52911d1` | 26L, 64 槽 Softmax + `(1-w)`, `exp=1` | `148.54M` | `4.1420` | `58.71` | `158.41` | `3.12% / 3955.22` | `26.50%` | `31.90%` | `21.84%` | `55.39%` | `5.09` | `5.08` | [Exp 02](exp-02-iris-1c-multislot.md) |
| **Gen 3: Iris-1C-v2**（解耦+L2） | `15fec1c` | 26L, 双卷积 + 软球 L2 + 纯衰减 + SoftRMS | `148.59M` | `3.9396` | `46.87` | `125.12` | `5.71% / 2159.88` | `26.97%` | `32.15%` | `20.82%` | `56.47%` | `5.85` | `6.19` | [Exp 03](exp-03-iris-1c-v2-decoupled.md) |
| **RWKV-7 `native`**（核心外部基线） | 外部对照 | 36L, 64×64 Householder 矩阵, 4C ReLU² | `149.95M` | `3.8647` | — | `115.06` | `10.44% / 772.73` | `26.73%` | `32.37%` | `21.33%` | `56.53%` | `5.94` | `5.21` | [Exp 01](exp-01-iris-v2-baseline.md) |
| **Gen 4: Iris-1C-v3 P1** | `6d91fd2` | 26L, 4C=2048, 零均值 L2 + `beta` + `v_first` | `147.84M` | `3.8117` | `41.16` | `106.64` | `11.72% / 691.13` | `27.13%` | `32.37%` | `21.84%` | `55.98%` | `5.87` | `6.22` | [Exp 05](exp-05-iris-1c-v3-dual-plan.md) |
| **Gen 4: Iris-1C-v3 P2** | `6d91fd2` | 34L, 8/3C=1344, 完整 Mixer v3 | `148.66M` | `3.8028` | `40.75` | `105.16` | `12.81% / 618.81` | `27.03%` | `31.99%` | `21.16%` | `56.37%` | `5.84` | `5.86` | [Exp 05](exp-05-iris-1c-v3-dual-plan.md) |
| **Gen 5: Iris-1C-v4 P1**（26L 破百） | `b44a167` | 26L 渐变 `[1408..2688]`, 头分层 + 槽擦除 | `147.91M` | `3.7466` | `38.49` | `99.13` | `12.79% / 572.61` | `26.81%` | `32.66%` | `21.84%` | `56.80%` | `6.34` | `5.98` | [Exp 08](exp-08-iris-1c-v4-025b-breakthrough.md) |
| **Gen 5: Iris-1C-v4 P2**（34L 破百） | `b44a167` | 34L 渐变 `[896..1792]`, 头分层 + 槽擦除 | `148.76M` | `3.7369` | `38.17` | `97.89` | `13.35% / 511.11` | `26.82%` | `32.07%` | `21.76%` | `57.51%` | `6.66` | `6.07` | [Exp 08](exp-08-iris-1c-v4-025b-breakthrough.md) |
| **Gen 6: Iris-1C-v5 Plan B** (`S2_15`) | `a571f8f` | 34L 渐变, 分频卷积 + 短头 1 槽 DC + 状态门 | `149.14M` | `3.7246` | `37.67` | `96.58` | `13.45% / 549.01` | `27.14%` | **`33.00%`** | **`22.53%`** | `56.80%` | `6.71` | `5.98` | [Exp 09](exp-09-iris-1c-v5-025b.md) |
| **Gen 6: Iris-1C-v5 Plan A** (`S2_12`) | `a571f8f` / `cfb8590` | 34L 渐变, v5 完整五件套（含 `H4–7` 稀疏擦写） | `149.17M` | `3.7267` | `37.81` | `96.39` | `14.46% / 513.68` | `27.08%` | `32.62%` | `22.44%` | `56.20%` | `6.18` | `6.05` | [Exp 09](exp-09-iris-1c-v5-025b.md) |
| **Gen 7: `v6-init100`**（亚军 / LAMBADA & HS 特化） | `6e26fe5` | 34L `taper=0.6`, 5 标量(`x=1.0`) + `S3b`, 1x LR (`60.4k / 46.4G`) | `149.17M` | `3.6969` | `36.62` | `93.09` | **`14.73%` 🏆** / `499.42` | **`27.17%` 🏆** | `32.20%` | `21.84%` | `56.75%` | `6.36` | `6.05` | [Exp 10](exp-10-iris-1c-v6-025b.md) |
| **Gen 7: `Iris-1C-v6` (`v6-init965` 官方 v6)** | `6e26fe5` + `cfb8590` | 34L `taper=0.6` `[512..2176]`, 5 标量(`x=0.965`) + `S3b`, 1x LR (`57.9k / 46.4G`) | `149.17M` | `3.6895` | `36.35` | `92.19` | `14.22% / 512.52` | `26.77%` | `32.49%` | `21.76%` | `57.78%` | `6.92` | `5.24` | [Exp 10](exp-10-iris-1c-v6-025b.md) |
| **🥈 Gen 8: `v7 Plan B` (`architecture-v7-stage-3-planb-s21-34l`)** | `v7` (`55d5168`, 已合入 `main`) | 34L `taper=0.6`, 通道 `96→512` 内容门 + 双键软擦 + `L0` 零擦, 1x LR (BF16) | `151.13M` | `3.6736` | `35.75` | `90.82` | `14.17% / 479.19` | `27.13%` | `31.90%` | **`22.53%`** | `56.58%` | `6.32` | `5.63` | [Exp 12](exp-12-iris-1c-v7-025b.md) |
| **👑 Gen 8: `Iris-1C-v7` (`architecture-v7-stage-3-plana-s28-34l` 官方冠军)** | **`v7` (`55d5168`, 已合入 `main`)** | **34L `taper=0.6`, 分头 `96→8` 内容门 + 双键软擦 + `L0` 零擦, 1x LR (BF16)** | **`149.47M`** | **`3.6681` 🏆** | **`35.54` 🏆** | **`90.14` 🏆** | `14.01%` / **`462.32` 🏆** | `27.02%` | `31.78%` | `22.35%` | **`57.94%` 🏆** | **`7.11` 🏆** | **`6.44` 🏆** | [Exp 12](exp-12-iris-1c-v7-025b.md) |

> 历史常识评测中，8819 的 6 个模型实际加载为 FP32，8818 的 6 个模型（含 `v6-init965`）为 BF16。精度核验见[归档 Exp 11](archive/2026-12-27-v6-lr-bisection-void/exp-11-v6-tuning-and-scaling.md)（旧调优记录已作废，仅历史存档）。

> 旧 Exp 11（v6 12L/34L 峰值 LR 二分调优与 1B/3B 放大）已于 2026-12-27 按用户指令**作废归档**，不参与当前决策；见[归档说明](archive/2026-12-27-v6-lr-bisection-void/VOID.md)与当前[交接文档](HANDOFF-v6-tuning-and-scaling.md)。

> **工程效率里程碑（`5a6801c` → `b44a167` → `a571f8f` → `02c033c` → `cfb8590` → `6e26fe5` → `55d5168` → `ce0a242`）**：Phase-2（`02c033c`）将 34L `v5 Plan A` 实训拉升至 `48.2k–52.5k tok/s`（`56.88 GiB`）；**Phase-3 S5（`cfb8590`）**进一步落地在线 Softmax FP32 CE + `50257→50304` 词表对齐 + 68 对 Residual+LN 融合 + 零拷贝打包 SwiGLU（53 核 / 201 特化 `0` spills），将 `mb=32` 推至 **`59.0k tok/s`（`-11.44 GiB` 至 `45.44 GiB`）**、`mb=52` 达 **`61.7k tok/s`**；**`Iris-1C-v6`（`6e26fe5`）**将 5 标量与零参 `S3b` 直接零溢出融合；**`Iris-1C-v7`（`55d5168`）**4 个新增/扩展 Triton 核 `0B spills / 0 PTX .local`，34L `mb=32` 实测 `59,962 tok/s (45.94 GiB)`；**`Iris-1C-v8` Stage 3A（`ce0a242`）**落地 4 个融合 cuBLAS GEMM + 7 个新零溢出 Triton 核（`21/21` 核 `0B spills / 0 PTX .local`），34L `B=256 (8×mb=32)` 实测 Plan A **`57,595 tok/s (-3.95%, 47.17 GiB)`**、Plan B **`55,157 tok/s (-8.01%, 47.07 GiB)`**。

---

## 四、瓶颈诊断 → 解决版本完整追溯矩阵（Master Traceability Table：`B1–B35`）

这张表按时间顺序记录了**每一个版本中通过法医级 MRI / 反事实消融定位出来的核心瓶颈**，以及它最终在哪个后续版本被解决（或当前在 `v8` Stage 3B 中的验证状态）：

| 编号 | 发现于 | 瓶颈与实测铁证症状 | 物理/工程根因 | 解决版本 / Commit | 解决后的量化验证证据 | 状态 |
| :--- | :---: | :--- | :--- | :---: | :--- | :---: |
| **B1** | [Exp 01](exp-01-iris-v2-baseline.md) (`e06890b`) | 1 槽 Iris-v2 新词反杀 RWKV-7（`6.084 vs 6.120`），但精确回想 `ind_exact` 落后 `+1.279`（`3.308 vs 2.029`）、`ind_rare` 差 9.3 倍 | 1D 向量状态每层仅 `1,024` 维（比 RWKV-7 少 32×），每头仅 1 个标量衰减，无法按 Key 寻址 | [Exp 02](exp-02-iris-1c-multislot.md) (`52911d1`) → [Exp 03](exp-03-iris-1c-v2-decoupled.md) (`15fec1c`) | 升级 `H=8, M=64, D=64` 多槽状态：`ind_exact` `3.308 → 3.014 → 2.032` 追平 RWKV-7，至 `v6` 已达 **`1.625 / 1.624`** | **已彻底解决** |
| **B2** | [Exp 02](exp-02-iris-1c-multislot.md) (`52911d1`) | 64 槽“糊柜”：`slot_cos = 0.83–0.87`，`S_erank` 仅 `1.86–2.45 / 64`，MQAR 死锁 `0.3%` | 共享 `causalconv` + 全正 Softmax + 随机 `W_read/W_write` 余弦仅 `0.045` | [Exp 03](exp-03-iris-1c-v2-decoupled.md) (`15fec1c`) | 双卷积解耦 + 带符号软球 L2 + `Ww.copy_(Wr)`：中层 `S_erank → 6.92`，WikiText 降 `-33.29` 至 `125.12` | **已解决** |
| **B3** | [Exp 02](exp-02-iris-1c-multislot.md) (`52911d1`) | 远距复现 `d256-1023` 零进步（`5.039 → 5.017`） | `(1 - write_gate)` 在糊写下把长记忆半衰期腰斩 60% | [Exp 03](exp-03-iris-1c-v2-decoupled.md) (`15fec1c`) | 移除 `(1 - write_gate)` 改纯逐槽衰减：`tau_p90` 恢复至 `240–465`，`d256-1023 → 4.796` | **已解决** |
| **B4** | [Exp 02](exp-02-iris-1c-multislot.md) (`52911d1`) | 严格先读后写下 `pos 0-7` 亏 `+0.065`、`novel_all` 亏 `+0.099` | 无参硬 `RMSNorm(1e-5)` 把空槽底噪放大 **40 倍** | [Exp 03](exp-03-iris-1c-v2-decoupled.md) (`15fec1c`) | 升级 `Soft-RMSNorm(eps=0.25, affine=True)`：Cache-Miss 判准升至 `97.5%` | **已解决** |
| **B5** | [Exp 02](exp-02-iris-1c-multislot.md) (`52911d1`) | `kp_read/write/decay` 有效秩仅 `107 / 106 / 76` | `Muon` 对整块 `kernel_proj` 联合正交化致三块梯度互挤 | [Exp 03](exp-03-iris-1c-v2-decoupled.md) (`15fec1c`) | `gate_muon` 分块正交化（`muon_chunks=2`）：有效秩飙升至 **`432 / 442`** | **已解决** |
| **B6** | [Exp 03](exp-03-iris-1c-v2-decoupled.md) (`15fec1c`) | 写模长锁死 `0.64 ± 0.04`，停用词写得比生僻词重；标量 `r_str` 帮倒忙 | 测度集中锁死方向模长；标量读门粒度过粗 | [Exp 05](exp-05-iris-1c-v3-dual-plan.md) (`6d91fd2`) | 独立写强 `beta` + 低秩 `out_gate`：深层 `beta` 自发演化出 `rare/stop = 2.18×` | **已解决** |
| **B7** | [Exp 03](exp-03-iris-1c-v2-decoupled.md) (`15fec1c`) | `fuzzy_rep` 占 70.4% 差距；深层 `L25 S_erank` 塌至 `1.85` (`sv1=0.87`) | 槽路由缺零均值中心化叠加停用词满写形成秩-1 直流墙 | [Exp 05](exp-05-iris-1c-v3-dual-plan.md) (`6d91fd2`) | 零均值 L2 + `beta` + `out_gate`：`S_erank` 升至 `9.01 / 9.61`，`sv1 → 0.16–0.23` | **已解决** |
| **B8** | [Exp 03](exp-03-iris-1c-v2-decoupled.md) (`15fec1c`) | `novel_all` 亏 `+0.087`；`kp_decay` 占 `6.82M` 能量仅 13% | `kp_decay` 冗余 + 26L 深度偏浅 + 缺首层字面直通 | [Exp 05](exp-05-iris-1c-v3-dual-plan.md) (`6d91fd2`) | `decay_lora=64` + 写端 `value_first(32)` + `34L / 8÷3C`：首超 RWKV-7 至 **`105.16`** | **已解决** |
| **B9** | [Exp 03](exp-03-iris-1c-v2-decoupled.md) (`15fec1c`) | 64 槽训练慢 55%（`32.8k tok/s`），反向扫描每步搬运 `~1.75 TB` | 串行 Triton 核反向 HBM 状态重放 + SM70 块数不足 | [Exp 04](exp-04-chunkwise-triton-sm70-sm80.md) (`8421146`) | Chunkwise `BT=64/BS=16` + 3D 网格：A800 提速 `1.23×`，V100 扫描提速 `1.87×` | **已解决** |
| **B10** | [Exp 05](exp-05-iris-1c-v3-dual-plan.md) (`6d91fd2`) | v3 门控+串行 Muon 吃掉提速（34L `29.9k / 68.8G`） | 碎片 PyTorch 门控 + 16 核 HBM 往返 + 3.4 万串行 Muon 核 | [Exp 06](exp-06-a800-sram-fusion-batched-muon.md) (`5a6801c`) | 16→5 零溢出 SRAM 核 + 6 融合核 + Batched Muon：26L `60.9k` / 34L `52.1k (-11.3G)` | **已解决** |
| **B11** | [Exp 05](exp-05-iris-1c-v3-dual-plan.md) (`6d91fd2`) | 单头 64 槽 220× 能量悬崖（后 16 槽占 `85.3%`），`novel` 与 `ind` 内战 | 同头内混铺 `tau = 1..512`，稳态能量 $\propto \tau_m/2$ | [Exp 08](exp-08-iris-1c-v4-025b-breakthrough.md) (`b44a167`) | 按头分层窄带 `1..2048`：`novel_all` 降 `-0.074` 至 `6.0413`，8-Key 寻针跃至 `84%/81%` | **已解决** |
| **B12** | [Exp 05](exp-05-iris-1c-v3-dual-plan.md) (`6d91fd2`) | 长程槽 `a_std` 仅 `0.002` 锁死；覆写 `86.7%` 略输 RWKV-7 | Sigmoid 在 `prior≈+5.6` 处梯度压扁 **70 倍** | [Exp 08](exp-08-iris-1c-v4-025b-breakthrough.md) (`b44a167`) | 融合纯对角槽擦除：`a_stdL` 涨 `6×–91×`，`v4-P1` 覆写 `87.30%` 首超 RWKV-7 | **已解决** |
| **B13** | [Exp 05](exp-05-iris-1c-v3-dual-plan.md) (`6d91fd2`) | `K=4` 卷积撕裂（`conv_k2_only` `novel +0.078` vs `ind_rare -0.057`） | 短语法与长键在同卷积核内拉扯 | [Exp 07](exp-07-iris-1c-v4-ablations-and-survey.md) / [Exp 09](exp-09-iris-1c-v5-025b.md) | 永久否决 RWKV shift；在 `v5` (`B19`) 以纯 Iris 分频卷积彻底根治 | **已彻底解决** |
| **B14** | [Exp 05](exp-05-iris-1c-v3-dual-plan.md) (`6d91fd2`) | 跨 token 静态各向异性 `w_static_bias = 0.20–0.36` | 零均值仅消常数轴，未消跨词锥体正漂移 | [Exp 09](exp-09-iris-1c-v5-025b.md) (`a571f8f`) | 升级为 `B16`，由短头 1 槽双向直流扫描 + 协同槽偏置彻底化解 | **演进为 `B16` 并解决** |
| **B15** | [Exp 05](exp-05-iris-1c-v3-dual-plan.md) (`6d91fd2`) | 浅层 FFN 过剩、`vg/og` 秩配比不均 | 均匀 FFN 宽度配比 | [Exp 08](exp-08-iris-1c-v4-025b-breakthrough.md) (`b44a167`) / [Exp 10](exp-10-iris-1c-v6-025b.md) (`6e26fe5`) | `v4` 落地 `taper=1/3 + vg64/og96` 破百；`v5` 永久封口 `vg64`；`v6` 加陡至 `taper=0.60` (`[512..2176]`) 释放最大深层容量 | **已彻底解决** |
| **B16** | [Exp 09](exp-09-iris-1c-v5-025b.md) (`b44a167` 尸检) | 相干直流杂波 `1.87×–3.07×` 碾崩深层读出秩至 `24–35` | 随机 `<r,w>_mn > 0` 令噪声按 $N$ 相干叠加 | [Exp 09](exp-09-iris-1c-v5-025b.md) (`a571f8f`) | 短头 `H0–3` 1 槽严格 RBW 双向直流扫描：12L 降 `-25~-31 PPL`，0.25B 读出秩涨 `+10~+29` 维 | **已解决** |
| **B17** | [Exp 09](exp-09-iris-1c-v5-025b.md) (`b44a167` 尸检) | `out_gate` 盲视（`corr ≈ 0`），造成精确不自信、新词过度自信的校准撕裂 | `out_gate(u_t)` 看不见读出是 Cache-HIT 还是 MISS | [Exp 09](exp-09-iris-1c-v5-025b.md) (`a571f8f`) | 状态感知 `out_gate`：深层 `og_corr` 升至 `+0.294`（`v6` 达 `+0.318`），`hit-miss = +0.112` | **已解决** |
| **B18** | [Exp 09](exp-09-iris-1c-v5-025b.md) (`b44a167` 尸检) | 冲突场景 `Stale/Sig = 2.3–3.1×`，稠密擦除砍 `tau_eff` `27×–94×` | `erase_proj` 稠密泄血且冲突点不擦不补 | [Exp 09](exp-09-iris-1c-v5-025b.md) (`a571f8f`) | `H4–7 ReLU(M·w²-1.5)` 稀疏擦写联动 + 槽偏置：LAMBADA `14.46%` (`z=+3.29` 胜 Plan B)，34L 寻针 `84%/62%/41%` | **已解决** |
| **B19** | [Exp 09](exp-09-iris-1c-v5-025b.md) (`b44a167` 尸检) | 共享 `K=4` 卷积撕裂短/长头频段 | `H0–3` 要 `K=4` 语法，`H4–7` 要 `K=2` 锐利键 | [Exp 09](exp-09-iris-1c-v5-025b.md) (`a571f8f`) | 纯 Iris 分频卷积 (`H0–3: K4, H4–7: K2`) + 四路融合卷积核，零 token-shift 根治 | **已解决** |
| **B20** | [Exp 09](exp-09-iris-1c-v5-025b.md) (`a571f8f` MRI) | LAMBADA 负长尾过度自信（均值 `513.68` vs 中位数 `+0.036`）与中层 `ffn/out` 负向干扰 | 盲目放行中层 `out` 与浅中层冗余 FFN，未命中时放大尾部误差 | [Exp 10](exp-10-iris-1c-v6-025b.md) (`6e26fe5`) | 5 标量解耦残差流（中核主动将 `res_out` 压至 `0.31–0.36`）+ `taper=0.60`：LAMBADA `unseen` PPL 狂降 **`-383 ~ -391`**（`3773.5 → 3390 / 3382`），`v6-init100` 首破 500 PPL 达 **`499.42 (14.73%)`**，`v6-init965` 降至 `512.52` | **已解决** |
| **B21** | [Exp 09](exp-09-iris-1c-v5-025b.md) (`a571f8f` MRI) | ① 工程项：`bandsplit` 拷贝与高寄存器核；② 架构项：`L20 / L25` 长头擦除塌至 `0.1% / 0.8%` 且看卷积滞后输入 | ① 非 split-K `bmm` 反传退化；② `erase/beta` 读滞后卷积态而非当前语义 `u_t` | 工程：[Exp 09](exp-09-iris-1c-v5-025b.md) (`02c033c`)；架构：[Exp 10](exp-10-iris-1c-v6-025b.md) (`6e26fe5`) | 工程 Phase-2 提速 `+16.7%–19.0%`；架构零参 **`S3b` (`use_content_aware_write_erase`)** 12L 反证值 `-11.41 PPL`，0.25B 救活深层长头擦除（`L20: 0.1→3.7%`, `L25: 0.8→7.1%`），真实覆写创历史新高 **`87.77%`**、合成覆写 **`96.9%`** | **双项均已彻底解决** |
| **B22** | [Exp 10](exp-10-iris-1c-v6-025b.md) (`v5-A` L2–L4 尸检) | 34L Pre-Norm 残差方差膨胀 + `out/hist/ffn` 支路幅值失衡 + 浅层 FFN 过剩（`drop_ffn_L0_10` 反升 LAMBADA） | 恒等残差无深度遗忘收缩，各支路共享固定 `1.0` 增益，`taper=1/3` 浅层偏宽 | [Exp 10](exp-10-iris-1c-v6-025b.md) (`6e26fe5`) | **5 标量解耦残差流（`+170` 标量，`x_init=0.965`）+ `taper=0.60`（严格 `1x LR`）**：12L 暴降 **`-240.60 PPL (1.562×)`**；0.25B 全 34 层 `h_out_rms` 锁稳 `[0.805, 1.261]`，Wiki **`92.19 (-4.20)`**、Slim **`36.35 (-1.47)`**、OpenSLM **`6.92`** 全历史第一！ | **已彻底解决** |
| **B23** | [Exp 10](exp-10-iris-1c-v6-025b.md) (`v5-A` L2 尸检) | 短头 `dc_over_s64 = 1.5×–7.4×`，拟测后置 RMSNorm / $\sqrt{M}$ 重标定 | 怀疑 64 槽与 1 槽归一化前量纲不匹配 | [Exp 10](exp-10-iris-1c-v6-025b.md) 消融封盘 | `V6_5 / S2_4 / S2_7 / S2_15` 全部系统证伪（LAMBADA 退 `+6.5k..+10.8k`，`S2_15` Wiki `+24.74`），证实原版 `v5` 归一化前对消不可动 | **已证伪并封盘** |
| **B24** | [Exp 10](exp-10-iris-1c-v6-025b.md) (`v5-A` L5 剖析) | Phase-2 后核心 64 槽扫描仅占 `8.33%`，外围 `V=50257` Turing GEMM / `copy_` / `LayerNorm` / `CE` 吞掉主要算力与 `11+ GiB` | `V=50257` 非对齐退化、全量 logits CE、68 对未融合 LN、双 GEMM SwiGLU | [Exp 10](exp-10-iris-1c-v6-025b.md) (`cfb8590`) | **Phase-3 S5 无损提速**：53 核 / 201 特化 `0` spills；34L `mb=32` `48.2k → 59.0k (+22.4%)`、显存 **`56.88 → 45.44 GiB (-11.44 GiB)`**，`mb=52` 达 **`61.7k`**；`v6` 实训达 `57.9k–60.4k / 46.41 GiB` | **已彻底解决** |
| **B25** | [Exp 10](exp-10-iris-1c-v6-025b.md) (`v6` 完训 MRI) | ① `v6-init965` 极远距 `d~2020` 寻针回落至 `18.8%`（`L30 er_act_h47=11.9%`）；② `IntIdx(acc) 5.24` vs `IntIdx(acc_norm) 6.92` 长度偏置，且严格 `1x LR` 优化器空间未释放 | 末层长头擦除过激 + 静态 `res_out` 挤压致短选项校准偏置 | [Exp 12](exp-12-iris-1c-v7-025b.md) (`v7` @ `55d5168`, 已合入 `main`) | `v7 Plan A` 将 `L30 er_act_h47` 从 `11.9%` 压回 `0.9%`（`d~2020` 回升至 `21.9%`，Plan B `34.4%`），且 **`IntIdx(acc)` 从 `5.24` 飙升至 `6.44`（14 模型第一）**，与 `IntIdx(norm)=7.11` 双破纪录！ | **架构项已解决（LR 另轨调优）** |
| **B26** | [Exp 12](exp-12-iris-1c-v7-025b.md) (`v6` 0.25B–3B 诊断) | `res_out_scale` 跨尺度坍缩 `0.416 → 0.145 → 0.107`，`8.91M` `out_proj` 闲置失能 | 无门控内容通路与历史记忆静态抢占残差流 | [Exp 12](exp-12-iris-1c-v7-025b.md) (`v7` @ `55d5168`, 已合入 `main`) | 对称 `SoftRMSNorm(SiLU(ctx_h))` + 分头 `96→8` 状态协同门控：`res_out` 解放至 `0.760`，中核动态关断比 **`12.7×`**（9/9 层 `r(cg,e_hit)<0`），12L 独降 `-11.60 PPL` | **已彻底解决** |
| **B27** | [Exp 12](exp-12-iris-1c-v7-025b.md) (`v6` 0.25B–3B 诊断) | 深层 `H4–7` 擦除灭绝（`0–2.2%`）、`L00` 饱和 `91.7%`，`S3b` 键盲致 `Stale/Sig=5.00×` | 擦写门仅看 `u_t` 盲于 `t-1` 寻址键 + ReLU 死区切断梯度 | [Exp 12](exp-12-iris-1c-v7-025b.md) (`v7` @ `55d5168`, 已合入 `main`) | `u_t+wh` 键值双感知 + `0.25*softplus(4*el)` + `L0` 严零擦：12L 独降 `-10.39 PPL`（超线性协同 `-2.85`）；0.25B 4K `d513-1024` 暴降 `-0.146` 至 `2.846`、合成覆写 **`98.4%`** | **已彻底解决** |
| **B28–B30** | [Exp 12](exp-12-iris-1c-v7-025b.md) (`v6` 0.25B–3B 诊断) | `H0–3` DC 符号反转 (`B28`)、`H4–7 K=2` 桥接与 `v_first` 僵化 (`B29`)、`e_hit` 漂移与词表范数爆炸 (`B30`) | 共享 Norm 耦合、锐利键 vs 桥接权衡与跨头竞争信息 | [Exp 12](exp-12-iris-1c-v7-025b.md) 消融证伪 | `V7_3..V7_7` 全部 5 项单因子在 12L 严控快筛中退步（`+1.45..+9.87 PPL`, LAM `+3.9%..+9.3%`），确证现有原版设计最优并封盘 | **已证伪并封盘** |
| **B31** | [Exp 12](exp-12-iris-1c-v7-025b.md) (`v7` 完训 MRI) | ① `v7 Plan A` 合成 8-Key 寻针中短距回落（`L01/L05 er_act_h47=25.9%/24.2%`）；② LAMBADA PPL 历史最低 `462.32` 但 Exact Acc `14.01%` 未超 `v6-100 14.73%` | 浅层软擦除偏激进 + `softplus` 零点微泄漏与残差总保持率 `0.0399` | 演进为 `B32–B35` (`v8` @ `ce0a242`) | 由 Gen 9 五层 MRI 拆解为 `B32–B35` 四项正交机理并在 40/40 12L 消融中验证（`S2D_4 394.88` / `S2D_5 395.03`） | **拆解为 `B32–B35` 推进** |
| **B32** | Gen 9 `v7` 5-Layer MRI | `H4–7` `Softplus4` 零下底噪泄漏 `35–61%`，持续侵蚀长程有效半衰期与寻针保持 | `0.25*softplus(4*el)` 零点斜率缓且无右移死区抑制 | `v8` Stage 3A (`ce0a242`, 已合入 `main`) | 零参 `use_h47_steep_shifted_erase` 压平零下泄漏（12L `er_floor → 0.6–0.7%`）；Stage 3A `21/21` 核 `0B spill` 验收通过 | **12L 已验证 · 34L Stage 3B 实训中** |
| **B33** | Gen 9 `v7` 5-Layer MRI | 浅/深层 FFN 与 `ctx` 互扰、跨层门控盲视（上游 `out_gate`/`ec` 决策无法传递至下游） | 层间仅靠主残差流传递语义，缺乏显式跨层控制信号与对称门控跳连 | `v8` Stage 3A (`ce0a242`, 已合入 `main`) | `use_agree_sym_skips` + `use_cross_layer_control_bus` + `use_ec_cumulative_bus`（Plan A `S2D_4`）：12L 首破 `< 395` 达 **`394.88 (-12.70 #1)`**、Slim **`116.39 (-4.16 #1)`**；Stage 3A `VERIFIER-PASS`（34L `57,595 tok/s, -3.95%`） | **12L 已验证 · 34L Stage 3B 实训中** |
| **B34** | Gen 9 `v7` 5-Layer MRI | 绑定词表 `we` 出现秩-1 词频锥（`sv1=148.3`），迫使深层消耗表示容量补偿静态词频偏置 | 绑定输出头无独立词频偏置项 `lm_head.bias` | `v8` Stage 3A (`ce0a242`, 已合入 `main`) | `use_lm_head_bias`（直接融入 `_FusedChunkedLinearCE`，零溢出）：与 `B32/B33` 合流驱动 `S2D_4 394.88 / S2D_5 395.03` | **12L 已验证 · 34L Stage 3B 实训中** |
| **B35** | Gen 9 `v7` 5-Layer MRI & 40/40 12L 消融 | 64 槽寻址锐化假设在 12L 消融中被证伪；发现零参平衡 **Leaky-SiLU** 槽寻址与 `ec_bus` 正交互补（合流 `S2D_6` 次加性退步至 `395.27`） | 过度锐化破坏多槽软路由冗余，而平衡 Leaky-SiLU 兼顾线性负区与非线性峰值 | `v8` Stage 3A (`ce0a242`, 已合入 `main`) | 零参 `use_leaky_silu_slot`（Plan B `S2D_5`）：12L Wiki **`395.03 (-12.55 #2)`**、LAM **`31,454.1 (-11.7% #2)`**、`novel/ind_exact/sp2tok/Needle` 全 #1；Stage 3A `VERIFIER-PASS`（34L `55,157 tok/s, -8.01%`） | **12L 已验证 · 34L Stage 3B 排队中** |

---

## 五、逐实验文档导航（Experiment Index）

| 序号 | 文档 | 覆盖 Commit / Branch | 核心主题与代表成果 |
| :---: | :--- | :---: | :--- |
| 01 | **[Exp 01: Iris-v2 单槽基线与深度归因](exp-01-iris-v2-baseline.md)** | `e06890b` | 修复 6 项底层缺陷 + 26L/4C SwiGLU/`ln0`/RWKV-7 init；WikiText-2 `181.60 → 162.68`；与 RWKV-7 (`115.06`) 对照锁定 1 槽回想瓶颈 (`ind_exact 3.308 vs 2.029`) |
| 02 | **[Exp 02: Iris-1C 64 槽门控覆写与法医诊断](exp-02-iris-1c-multislot.md)** | `52911d1` | 首版 64 槽 Softmax + `(1-w)` 覆写 + FP32 串行 Triton 扫描；WikiText-2 `158.41` / Slim `58.71`；MRI + MQAR 揭露共享卷积、正锥糊柜、长记腰斩、硬 RMSNorm 放大空槽 4 大瓶颈 |
| 03 | **[Exp 03: Iris-1C-v2 解耦卷积、球面 L2 与深层诊断](exp-03-iris-1c-v2-decoupled.md)** | `15fec1c` | 双卷积解耦 + 带符号软单位球 L2 + 纯衰减 + Soft-RMSNorm + `Ww=Wr` + 分块 Muon；WikiText-2 暴降 `-33.29` 至 **`125.12`**（Slim `46.87`），`ind_exact 2.032` 正面追平 RWKV-7 |
| 04 | **[Exp 04: Chunkwise 分块 Triton 扫描与双卡验证 (SM70/SM80)](exp-04-chunkwise-triton-sm70-sm80.md)** | `8421146` | `BT=64/BS=16` 全负指数分块矩阵乘 + Stage 1/3 `32×32` 3D 网格 + `--allow-code-change` 安全续训；A800 提速 `1.23×`、V100 单层扫描提速 `1.87×` |
| 05 | **[Exp 05: Iris-1C-v3 双方案正面反超 RWKV-7 与 5 大新瓶颈](exp-05-iris-1c-v3-dual-plan.md)** | `6d91fd2` | 零均值 L2 + 过卷积 `beta` + 低秩衰减/输出门 + 写端 `value_first`；**方案 1 (`106.64`) / 方案 2 (`105.16`) 双双碾压 RWKV-7 (`115.06`)**；Suite A–D 揭露 220× 槽能量悬崖等 5 个新瓶颈 |
| 06 | **[Exp 06: A800 (SM80) SRAM 核融合与 Batched Muon](exp-06-a800-sram-fusion-batched-muon.md)** | `5a6801c` | 16→5 零 spill SRAM 扫描（零 HBM `A/dA`）+ SM80 `tf32`/`ieee` 自动路由 + 6 个融合 Triton 核 + Batched Muon；**26L `60.9k tok/s (-9.72 GiB)` / 34L `52.1k tok/s (-11.27 GiB)`** |
| 07 | **[Exp 07: Iris-1C-v4 纯原生消融与 12 篇架构调研](exp-07-iris-1c-v4-ablations-and-survey.md)** | v4 消融（已定稿） | Stage 1 + Stage 2 + Plan B 消融：永久否决 RWKV shift（`S2_1` 赢 `S2_3`）与合并投影（`V6 +90.6`），锁死 **`v4` 三件套（按头分层 + 融合槽擦除 + 渐变 FFN & `vg64/og96`）** |
| 08 | **[Exp 08: Iris-1C-v4 双方案 0.25B 突破百点](exp-08-iris-1c-v4-025b-breakthrough.md)** | `b44a167` | 按头分层 `1..2048` + Triton 融合纯对角槽擦除 + 等参数渐变 FFN；**v4-P1 (`99.13 / 38.49`, `72.0m`) 与 v4-P2 (`97.89 / 38.17`, `81.1m`, `-17.17` vs RWKV-7)** 双双打穿 100 PPL 大关 |
| 09 | **[Exp 09: Iris-1C-v5 纯原生五件套 0.25B 决战与全代际 LAMBADA 验收](exp-09-iris-1c-v5-025b.md)** | `a571f8f` / `02c033c` | 五层深挖 `B16–B19` + 25 组纯原生消融 + Phase-2 SM80 核融合提速（`02c033c`: `48.2k–52.5k`, `0` spills）；**Plan A (`S2_12`) 登基官方 v5：Wiki `96.39` / Slim `37.81` / LAMBADA `14.46%` (`z=+9.95` vs RWKV-7) / 8-Key `84%/62%/41%`** |
| 10 | **[Exp 10: Iris-1C-v6 解耦 5 标量残差流、Phase-3 提速与 12 模型六榜 OpenSLM 验收](exp-10-iris-1c-v6-025b.md)** | `cfb8590` / `6e26fe5` | 五层法医定位 `B20–B24` + Phase-3 S5 无损提速（`59.0k–61.7k`, `-11.44 GiB`）+ 38 组纯原生消融；`v6-init965` 登基官方 `Iris-1C-v6`（Wiki `92.19` / Slim `36.35` / OpenSLM `IntIdx 6.92`）；亚军 `v6-init100` 首破 LAMBADA 500 PPL (`14.73% / 499.42`) |
| 12 | **[Exp 12: Iris-1C-v7 状态协同分头内容门与键值双感知软擦写（0.25B 14 模型同精度六榜验收）](exp-12-iris-1c-v7-025b.md)** | **`v7` (`55d5168`, 已合入 `main`)** | 跨尺度 (`0.25B/1B/3B`) 五层诊断 `B26–B30` + 16 组严格 `1x LR` 消融 + 4 核 `0B spill` Triton 融合 + Gate 3A `VERIFIER-PASS`；**Plan A (`architecture-v7-stage-3-plana-s28-34l`, `+0.30M`) 7/8 轴登基官方 `Iris-1C-v7`：Wiki `90.14 (-2.05)` / Slim `35.54 (-0.81)` / LAMBADA `462.32 PPL` 历史新低 / 严格 BF16 OpenSLM `IntIdx(norm) 7.11` & `IntIdx(acc) 6.44` 双创 14 模型第一 / 4K `4.1089` / 合成覆写 `98.4%` / 12.7× 动态内容门关断**；双决赛模型均已完成 HF 独立分支归档与 verify-then-prune |

---

## 六、分支拓扑与核心代码地图（HEAD `main / v8 (ce0a242)`）

### 1. 四分支拓扑（单仓库洁净结构）
- **`main`**：始终指向最新 Verifier 通过版本 + GitHub Pages（`docs/index.html`）。
- **`v6`**（`3133499`）：锁定 `Iris-1C-v6`（`e905c22`）代码快照 + `v6` 10B LR 调优与放大交接文档（[`HANDOFF-v6-tuning-and-scaling.md`](HANDOFF-v6-tuning-and-scaling.md)）。
- **`v7`**（`55d5168`，已 `--no-ff` 合入 `main` @ `14ad2df`）：定版 `Iris-1C-v7`（Gen 8）代码与测试（[`tests/test_iris_v7.py`](../tests/test_iris_v7.py)）。
- **`v8`**（`ce0a242`，已 `--no-ff` 合入 `main` @ `8f368a5`）：活跃 `Iris-1C-v8`（Gen 9）分支，含 Gate 3A `VERIFIER-PASS` opt-in 代码与测试（[`tests/test_iris_v8.py`](../tests/test_iris_v8.py)）。

### 2. 核心代码定位（`v8` @ `ce0a242`）
- **模型定义、Phase-3 融合 CE/LN 与 `v6 / v7 / v8` 配置**：[`models/modeling_iris.py`](../models/modeling_iris.py)（[`_FusedLayerNorm`](../models/modeling_iris.py#L355)、[`_FusedResidualLayerNorm`](../models/modeling_iris.py#L479)、[`_pad_vocab_weight`](../models/modeling_iris.py#L791)、支持可选 `lm_head.bias` 的在线 Softmax FP32 分块 CE [`_FusedChunkedLinearCE`](../models/modeling_iris.py#L814)、[`IrisConfig`](../models/modeling_iris.py#L1295) 含 v7+v8 opt-in 开关 [`#L1351-L1360`](../models/modeling_iris.py#L1351-L1360)、[`Block`](../models/modeling_iris.py#L1699)、[`IrisForCausalLM`](../models/modeling_iris.py#L1832)）
- **核心混合器与零溢出 SM80 Triton 算子库（`21/21` 核 `0B spills / 0 PTX .local`）**：[`models/utils/causalKernelMixer.py`](../models/utils/causalKernelMixer.py)（[`_FusedBandsplitWHProj`](../models/utils/causalKernelMixer.py#L8709)、[`_FusedBandsplitRHProj`](../models/utils/causalKernelMixer.py#L8975)、[`_FusedReadWriteDecayPrepBand`](../models/utils/causalKernelMixer.py#L9156)、[`_FusedScanShortDCRMSNormEnergy`](../models/utils/causalKernelMixer.py#L9660)、[`_FusedHistoryOutProj`](../models/utils/causalKernelMixer.py#L10090)、[`_FusedMixerUProj`](../models/utils/causalKernelMixer.py#L10265)、[`_FusedHistoryOutProjCoord`](../models/utils/causalKernelMixer.py#L10554)、[`_FusedHistoryOutProjV8`](../models/utils/causalKernelMixer.py#L10965)、4 个 v8 堆叠 cuBLAS GEMM 融合算子 [`_FusedEcInProj`](../models/utils/causalKernelMixer.py#L11674) / [`_FusedPrevOgProj`](../models/utils/causalKernelMixer.py#L11827) / [`_FusedCurEcProj`](../models/utils/causalKernelMixer.py#L11927) / [`_FusedOgCgUpProj`](../models/utils/causalKernelMixer.py#L12034)、严守 3 张量契约的 [`CausalSplitProjection`](../models/utils/causalKernelMixer.py#L12394) 与 [`Mixer`](../models/utils/causalKernelMixer.py#L12998)）
- **前馈网络与 Phase-3 零拷贝打包 SwiGLU**：[`models/utils/denseSwiGLU.py`](../models/utils/denseSwiGLU.py)
- **批量 Muon 与严格 `1x LR` 优化器分组**：[`training/muon.py`](../training/muon.py)、[`training/core.py`](../training/core.py)
- **训练、评测与重算入口**：[`train.py`](../train.py)（v7 CLI 开关 [`#L125-L127`](../train.py#L125-L127)、v8 CLI 开关 [`#L129-L134`](../train.py#L129-L134)、`enable_recompute` [`#L262-L330`](../train.py#L262-L330)）、[`training/engine.py`](../training/engine.py)、[`evaluate.py`](../evaluate.py)、[`evaluation/inputs.py`](../evaluation/inputs.py)、[`evaluation/protocol.json`](../evaluation/protocol.json)
- **自动化验证测试套件（`23/23` PASS）**：[`tests/test_iris_v7.py`](../tests/test_iris_v7.py)（13 项）、[`tests/test_iris_v8.py`](../tests/test_iris_v8.py)（10 项）
- **HF 纯权重归档清单（`13/13` 独立分支，LFS SHA256 核验）**：[`runs/arch-hf-archive/MANIFEST.json`](../runs/arch-hf-archive/MANIFEST.json)（仓库：[Xiaoyan97/iris-v2](https://huggingface.co/Xiaoyan97/iris-v2)）
- **交接文档**：[`HANDOFF-v6-tuning-and-scaling.md`](HANDOFF-v6-tuning-and-scaling.md)（μP `d_model=128 × 1B token × 7` 次 LR 快筛；旧 12L/34L 二分已作废归档）
