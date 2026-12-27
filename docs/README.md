# Iris-v2 实验研究与架构演进总览

本目录系统归档了 `iris-v2` 从初始单槽基线（Commit `e06890b`，WikiText-2 `162.68`）演进至 **Iris-1C-v3**（`6d91fd2`，`105.16`）、**A800 全栈核融合引擎**（`5a6801c`）、**Iris-1C-v4**（`b44a167`，双方案破百 `99.13 / 97.89`）、**Iris-1C-v5**（`a571f8f` + Phase-2 `02c033c` + Phase-3 S5 `cfb8590`，`96.39 / 37.81 / 14.46%`）直至最新官方冠军 **Iris-1C-v6**（Gen 7，架构 Commit **`6e26fe5`** + Phase-3 S5 **`cfb8590`**，**`v6-init965`**：WikiText-2 **`92.19`** / Slim Full Val **`36.35`** / OpenSLM $\text{Int Index}_{\text{no-AM}}$ **`6.92`（12 模型历史第一）** / OpenAI LAMBADA `14.22% / 512.52`［亚军 **`v6-init100`** 创史上首个 Sub-500 **`14.73% / 499.42`** 与 HellaSwag **`27.17%`**］，正面甩开 RWKV-7 native **`-22.87` WikiText PPL** 与 **`+0.98` OpenSLM `IntIdx`**；单卡 A800 34L `mb=32, rc=0` 全程实训仅 **`72.0 min / 57.9k tok/s`**［`v6-init100` **`69.1 min / 60.4k tok/s`**］、峰值显存 **`46.41 GiB`**，35 Triton 核 / 424 特化 `0` spills、`0` atomics、`0` host syncs）的完整实验记录、法医级机理诊断与瓶颈追溯账本。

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
   - [`CausalSplitProjection.forward()`](../models/utils/causalKernelMixer.py#L9555) 始终严格返回 3 个张量 `(read_gate, write_gate, time_decay)`（开启 `use_cache=True` 时返回 `((read_gate, write_gate, time_decay), next_past)`）；模型骨干全部核心命名（`we`, `norm_after_embedding`, `block`, `norm_before_lm_head`, `lm_head`, `ln1`, `ln2`, `mixer`, `ffn`, `causalconv`, `read_conv`, `kernel_proj`, `ctx_proj`, `group_norm`, `out_proj`, `history_proj`, `retention_prior` 等）跨代保持 100% 稳定，所有 `v5 / v6` 开关默认 `False / 1.0` 保持老点位级兼容。

---

## 二、统一实验口径与六榜 + OpenSLM $\text{Int Index}_{\text{no-AM}}$ 评测协议

所有 0.25B 主实验严格锁死同一套数据、种子、优化器与评测协议（参见 [`train.py`](../train.py)、[`evaluate.py`](../evaluate.py) 与 [`evaluation/protocol.json`](../evaluation/protocol.json)）：

- **训练语料与超参**：SlimPajama `data-025b`（数据前缀 SHA-256 `8be0853792c27c1c...`），共 `250,085,376` tokens，`954` 步，`effective_batch = 256`，上下文 `T = 1024`，`seed = 2027`，`CountedMuon` + Warmup-Cosine（`peak_lr=2e-3, warmup=50`，`v6` 全程严格 `1x LR`），训练精度 `bf16_amp`（扫描与门控全程 FP32）。
- **核心语言建模与长程理解三榜（FP32）**：
  - **WikiText-2 `word_ppl`**：`62` 篇文档、`241,335` 词、`297` 窗口、`272,031` 目标 token，严格校验分词器与数组 SHA-256。
  - **SlimPajama Full Val `token_ppl`**：`slim_eval_shards3_4.npz`，`2,000` 窗口 × `1,023` = `2,046,000` 目标 token（诊断对比中的 `Slim200` 为前 `200` 窗）。
  - **OpenAI LAMBADA `acc / word_ppl`**：官方 `lambada_test.jsonl` 全部 `5,153` 篇故事尾词预测（`6,573` 个目标 token，`max_seq_len = 225` 零截断，SHA-256 `4aa8d02cd17c719165fc8a7887fddd641f43fcafa4b1c806ca8abc31fabdb226`），FP32 前向 + `float64` `log_softmax`（已合入 [`evaluate.py`](../evaluate.py) `--lambada`）。
- **下游常识与科学推理四榜 + OpenSLM $\text{Int Index}_{\text{no-AM}}$（统一 `lm_eval` 0-shot, `dtype=bfloat16`, `batch_size=32`）**：
  - 对全部 **12 个 0.25B 模型**统一评测 `hellaswag`（chance `25%`）、`arc_easy`（`25%`）、`arc_challenge`（`25%`）、`piqa`（`50%`），所有表格严格**独立分列 `ARC-Easy` 与 `ARC-Challenge`**；
  - OpenSLM 综合智力指数（无 Arithmetic/MMLU 项故记为 `no-AM`；以 `acc_norm` 为主口径并附 `acc` 参考，均基于未舍入原始浮点精度计算）：
    $$N(s, c) = 100 \times \frac{s - c}{100 - c}, \qquad \text{Int Index}_{\text{no-AM}} = \frac{N(H, 25) + N\!\left(\frac{E + C}{2}, 25\right) + N(P, 50)}{3} = \frac{4H + 2E + 2C + 6P - 500}{9}$$

---

## 三、0.25B 全代际 12 模型六榜 + OpenSLM 总榜（Leaderboard）

| 模型版本 | Commit | 架构配置 | 参数量 | Last-20 Loss | Slim Full Val ↓ | **WikiText-2 ↓** | **OpenAI LAMBADA `acc ↑ / ppl ↓`** | HS (`norm`) | ARC-E (`norm`) | ARC-C (`norm`) | PIQA (`norm`) | **OpenSLM `IntIdx` (`norm`) ↑** | `IntIdx` (`acc`) | 详述 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Iris SR (`decay-aligned`, seed 2027) | 历史基线 | 21L, 1 槽, FFN=2720, 无 `ln0` | `147.23M` | `4.2116` | — | `181.60` | — | — | — | — | — | — | — | [Exp 01](exp-01-iris-v2-baseline.md) |
| **Gen 1: Iris-v2**（单槽重筑） | `e06890b` | 26L, 1 槽 `exp=2`, 4C=2048, `ln0` | `149.16M` | `4.1455` | — | `162.68` | `1.80% / 5706.80` | `25.90%` | `32.20%` | `21.50%` | `56.04%` | `5.25` | `5.44` | [Exp 01](exp-01-iris-v2-baseline.md) |
| **Gen 2: Iris-1C**（64 槽首版） | `52911d1` | 26L, 64 槽 Softmax + `(1-w)`, `exp=1` | `148.54M` | `4.1420` | `58.71` | `158.41` | `3.12% / 3955.22` | `26.50%` | `31.90%` | `21.84%` | `55.39%` | `5.09` | `5.08` | [Exp 02](exp-02-iris-1c-multislot.md) |
| **Gen 3: Iris-1C-v2**（解耦+L2） | `15fec1c` | 26L, 双卷积 + 软球 L2 + 纯衰减 + SoftRMS | `148.59M` | `3.9396` | `46.87` | `125.12` | `5.71% / 2159.88` | `26.97%` | `32.15%` | `20.82%` | `56.47%` | `5.85` | `6.19` | [Exp 03](exp-03-iris-1c-v2-decoupled.md) |
| **RWKV-7 `native`**（核心外部基线） | 外部对照 | 36L, 64×64 Householder 矩阵, 4C ReLU² | `149.95M` | `3.8647` | — | `115.06` | `10.44% / 772.73` | `26.73%` | `32.37%` | `21.33%` | `56.53%` | `5.94` | `5.21` | [Exp 01](exp-01-iris-v2-baseline.md) |
| **Gen 4: Iris-1C-v3 P1** | `6d91fd2` | 26L, 4C=2048, 零均值 L2 + `beta` + `v_first` | `147.84M` | `3.8117` | `41.16` | `106.64` | `11.72% / 691.13` | `27.13%` | `32.37%` | `21.84%` | `55.98%` | `5.87` | **`6.22`** | [Exp 05](exp-05-iris-1c-v3-dual-plan.md) |
| **Gen 4: Iris-1C-v3 P2** | `6d91fd2` | 34L, 8/3C=1344, 完整 Mixer v3 | `148.66M` | `3.8028` | `40.75` | `105.16` | `12.81% / 618.81` | `27.03%` | `31.99%` | `21.16%` | `56.37%` | `5.84` | `5.86` | [Exp 05](exp-05-iris-1c-v3-dual-plan.md) |
| **Gen 5: Iris-1C-v4 P1**（26L 破百） | `b44a167` | 26L 渐变 `[1408..2688]`, 头分层 + 槽擦除 | `147.91M` | `3.7466` | `38.49` | `99.13` | `12.79% / 572.61` | `26.81%` | `32.66%` | `21.84%` | `56.80%` | `6.34` | `5.98` | [Exp 08](exp-08-iris-1c-v4-025b-breakthrough.md) |
| **Gen 5: Iris-1C-v4 P2**（34L 破百） | `b44a167` | 34L 渐变 `[896..1792]`, 头分层 + 槽擦除 | `148.76M` | `3.7369` | `38.17` | `97.89` | `13.35% / 511.11` | `26.82%` | `32.07%` | `21.76%` | `57.51%` | `6.66` | `6.07` | [Exp 08](exp-08-iris-1c-v4-025b-breakthrough.md) |
| **Gen 6: Iris-1C-v5 Plan B** (`S2_15`) | `a571f8f` | 34L 渐变, 分频卷积 + 短头 1 槽 DC + 状态门 | `149.14M` | `3.7246` | `37.67` | `96.58` | `13.45% / 549.01` | `27.14%` | **`33.00%`** | **`22.53%`** | `56.80%` | `6.71` | `5.98` | [Exp 09](exp-09-iris-1c-v5-025b.md) |
| **Gen 6: Iris-1C-v5 Plan A** (`S2_12`) | `a571f8f` / `cfb8590` | 34L 渐变, v5 完整五件套（含 `H4–7` 稀疏擦写） | `149.17M` | `3.7267` | `37.81` | `96.39` | `14.46% / 513.68` | `27.08%` | `32.62%` | `22.44%` | `56.20%` | `6.18` | `6.05` | [Exp 09](exp-09-iris-1c-v5-025b.md) |
| **Gen 7: `v6-init100`**（亚军 / LAMBADA & HS 特化） | `6e26fe5` | 34L `taper=0.6`, 5 标量(`x=1.0`) + `S3b`, 1x LR (`60.4k / 46.4G`) | `149.17M` | `3.6969` | `36.62` | `93.09` | **`14.73% / 499.42` 🏆** | **`27.17%` 🏆** | `32.20%` | `21.84%` | `56.75%` | `6.36` | `6.05` | [Exp 10](exp-10-iris-1c-v6-025b.md) |
| **👑 Gen 7: `Iris-1C-v6` (`v6-init965` 官方冠军)** | **`6e26fe5` + `cfb8590`** | **34L `taper=0.6` `[512..2176]`, 5 标量(`x=0.965`) + `S3b`, 1x LR (`57.9k / 46.4G`)** | **`149.17M`** | **`3.6895`** | **`36.35` 🏆** | **`92.19` 🏆** | `14.22% / 512.52` | `26.77%` | `32.49%` | `21.76%` | **`57.78%` 🏆** | **`6.92` 🏆** | `5.24` | [Exp 10](exp-10-iris-1c-v6-025b.md) |

> **工程效率里程碑（`5a6801c` → `b44a167` → `a571f8f` → `02c033c` → `cfb8590` → `6e26fe5`）**：Phase-2（`02c033c`）将 34L `v5 Plan A` 实训拉升至 `48.2k–52.5k tok/s`（`56.88 GiB`）；**Phase-3 S5（`cfb8590`）**进一步落地在线 Softmax FP32 CE + `50257→50304` 词表对齐 + 68 对 Residual+LN 融合 + 零拷贝打包 SwiGLU（53 核 / 201 特化 `0` spills），将 `mb=32` 推至 **`59.0k tok/s`（`-11.44 GiB` 至 `45.44 GiB`）**、`mb=52` 达 **`61.7k tok/s`**；**`Iris-1C-v6`（`6e26fe5`）**将 5 标量与零参 `S3b` 直接零溢出融合（35 核 / 424 特化 `0` spills、`0` atomics、`0` host syncs），完整 0.25B 954 步实训 **`v6-init965` 仅 `72.04 min / 57.9k tok/s / 46.41 GiB`**、**`v6-init100` 仅 `69.14 min / 60.4k tok/s / 46.41 GiB`**（较 `v5-A` 首版提速 **`+41.9% ~ +48.1%`**、省 **`12.30 GiB`** 显存！）。

---

## 四、瓶颈诊断 → 解决版本完整追溯矩阵（Master Traceability Table：`B1–B25`）

这张表按时间顺序记录了**每一个版本中通过法医级 MRI / 反事实消融定位出来的核心瓶颈**，以及它最终在哪个后续版本被解决（或当前在 `v6` 中的开放状态）：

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
| **B25** | [Exp 10](exp-10-iris-1c-v6-025b.md) (`v6` 完训 MRI) | ① `v6-init965` 极远距 `d~2020` 寻针回落至 `18.8%`（`L30 er_act_h47=11.9%`）且 steps 10–20 有短暂梯度尖峰（`9.89–10.19`）；② `IntIdx(acc) 5.24` vs `IntIdx(acc_norm) 6.92` 长度偏置，且 `v6` 全程锁死严格 `1x LR` 未做优化器调优 | ① 均匀 `0.965` 初始 `0.965^68≈0.089` 阻尼与末层擦除偏激进；② `ARC-C` 短选项先验及未释放 LR/调度器空间 | 下一阶段（LR 调优 + `v7`） | 已定位完训 34L 分层剖面（浅层 `1.00–1.07`、中层 `0.94–0.97`、末层 `0.78`），为按层初值、末层长头保护与独立 LR/调度器优化指明路线 | **开放（LR 调优 & `v7` 蓝图）** |

---

## 五、逐实验文档导航（Experiment Index）

| 序号 | 文档 | 覆盖 Commit | 核心主题与代表成果 |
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
| 10 | **[Exp 10: Iris-1C-v6 解耦 5 标量残差流、Phase-3 提速与 12 模型六榜 OpenSLM 验收](exp-10-iris-1c-v6-025b.md)** | **`cfb8590` / `6e26fe5`** | 五层法医定位 `B20–B24` + **Phase-3 S5 无损提速（`cfb8590`：`59.0k–61.7k`, `-11.44 GiB`, `0` spills）** + **38 组纯原生消融（12L 严格 `1x LR` `S3_9` 暴降 `-240.60 PPL / 1.562×`）** + 34L 稳态吸引子物理发现；**`v6-init965` 6/8 轴完胜登基官方 `Iris-1C-v6`（Wiki `92.19` / Slim `36.35` / OpenSLM `IntIdx 6.92` 12 模型第一 / 覆写 `87.77%` / 合成覆写 `96.9%` / 4K `4.1557` / `72.0m / 57.9k / 46.41 GiB`）；亚军 `v6-init100` 首破 LAMBADA 500 PPL (`14.73% / 499.42`) & HellaSwag `27.17%` 第一！** |

---

## 六、核心代码地图（HEAD `6e26fe5` / `1a7bb85`）

- **模型定义、Phase-3 融合 CE/LN 与 `v6` 5 标量残差流**：[`models/modeling_iris.py`](../models/modeling_iris.py)（在线 Softmax FP32 分块 CE [`_FusedChunkedLinearCE`](../models/modeling_iris.py#L799) + `V: 50257→50304` 填充 [`_pad_vocab_weight`](../models/modeling_iris.py#L776)、含 `HAS_SX/HAS_SD` 标量缩放的 [`_FusedResidualLayerNorm`](../models/modeling_iris.py#L464) 与 [`_FusedLayerNorm`](../models/modeling_iris.py#L340)、`IrisConfig` 含 5 个 v5 + 3 个 v6 opt-in 开关、[`layer_intermediate_sizes`](../models/modeling_iris.py#L1482)、[`Block`](../models/modeling_iris.py#L1520)、[`IrisForCausalLM`](../models/modeling_iris.py#L1609)、[`_init_rwkv7_weights`](../models/modeling_iris.py#L1631)）
- **核心混合器与零溢出 SM80 Triton 算子库**：[`models/utils/causalKernelMixer.py`](../models/utils/causalKernelMixer.py)（串行/5 核 SRAM Chunkwise 扫描、v3/v4/v5/v6 融合算子全栈——含 35 核 / 424 特化 `0` spills、`0` `tl.atomic_*`、滑窗 `K=4` 四路卷积、打包 2D cuBLASLt 分频投影 [`_FusedBandsplitWHProj`](../models/utils/causalKernelMixer.py#L7081) / [`_FusedBandsplitRHProj`](../models/utils/causalKernelMixer.py#L7258)、支持零参 `S3b` 的零转置预处理 [`_FusedReadWriteDecayPrepBand`](../models/utils/causalKernelMixer.py#L7439) 与 [`_FusedMixerUProj`](../models/utils/causalKernelMixer.py#L8514)、四合一扫描 [`_FusedScanShortDCRMSNormEnergy`](../models/utils/causalKernelMixer.py#L7909)、含 `res_hist_scale / res_out_scale` 反向重算融合的 [`_FusedHistoryOutProj`](../models/utils/causalKernelMixer.py#L8339)、[`CausalSplitProjection`](../models/utils/causalKernelMixer.py#L9045)（[`forward`](../models/utils/causalKernelMixer.py#L9555) 严守 3 张量契约）、[`Mixer`](../models/utils/causalKernelMixer.py#L9569)）
- **前馈网络与 Phase-3 零拷贝打包 SwiGLU**：[`models/utils/denseSwiGLU.py`](../models/utils/denseSwiGLU.py)（[`_FusedSiLUMul`](../models/utils/denseSwiGLU.py#L137)、[`_FusedGateUpSiLUMul`](../models/utils/denseSwiGLU.py#L168)、[`DenseSwiGLU`](../models/utils/denseSwiGLU.py#L290)）
- **批量 Muon 与严格 `1x LR` 优化器分组**：[`training/muon.py`](../training/muon.py)（`_newton_schulz_batched`, `Muon`）、[`training/core.py`](../training/core.py)（`CountedMuon`, [`make_optimizer`](../training/core.py#L34) 含 `is_v5_adam` + 5 标量严格 `1x LR` `wd=0.0` 路由 [`#L61-L97`](../training/core.py#L61-L97), `lr_at`, `micro_plan`）
- **训练与评测入口**：[`train.py`](../train.py)（含 `--use-decoupled-residual-stream`, `--residual-x-init`, `--use-content-aware-write-erase` [`#L100-L102`](../train.py#L100-L102)）、[`training/engine.py`](../training/engine.py)、[`evaluate.py`](../evaluate.py)、[`evaluation/inputs.py`](../evaluation/inputs.py)、[`evaluation/protocol.json`](../evaluation/protocol.json)
- **交接文档**:[HANDOFF-v6-tuning-and-scaling.md](HANDOFF-v6-tuning-and-scaling.md)(v6 超参调优与 1B/3B tokens 放大)
