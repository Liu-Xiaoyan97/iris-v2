# Iris-v2 实验研究与架构演进总览

本目录系统归档了 `iris-v2` 从初始单槽基线（Commit `e06890b`，WikiText-2 `162.68`）演进至 **Iris-1C-v3**（Commit `6d91fd2`，WikiText-2 `105.16`）、**A800 全栈核融合引擎**（Commit `5a6801c`）直至纯原生 **Iris-1C-v4**（Commit `b44a167`，双方案双双打穿 100 PPL 大关：**`99.13` / `97.89`**，正面甩开 RWKV-7 native **`17.17` PPL** 且训练提速 **`+72.1%`**）的完整实验记录、法医级机理诊断与瓶颈追溯账本。

---

## 一、项目第一性原理（不可动摇的核心契约）

所有架构迭代、内核重写与消融筛选均严格遵守以下 **4 条第一性原理**：

1. **100% Iris 原生（纯对角多槽线性递推）**：
   - 坚持每头 $M$ 槽的纯标量/纯对角线性递推（$S_t = \operatorname{diag}(a_t) S_{t-1} + w_t v_t^\top$），**不抄 RWKV 的 Householder 非对角 2D 矩阵擦除**，也**不抄 RWKV 的 `1-step token-shift`**（已在 [Exp 07](exp-07-iris-1c-v4-ablations-and-survey.md) 中由纯原生 `S2_1` 正面击败带 token-shift 的 `S2_3` 所证实）。
2. **严格先读后写（`read_before_write=True`）**：
   - 时刻 $t$ 的历史读出严格定义为 $\text{states}_t = r_t^\top S_{t-1}$（仅包含严格过去 $< t$ 的信息），随后再将当前 token 写入 $S_t$；绝不与当前内容分支重复计数，默认与因果推理缓存 `use_cache=True` 完全一致。
3. **内容投影与历史投影严格解耦**：
   - 当前步内容通路 `out_proj(F.silu(ctx))` 与循环历史通路 `history_proj(hist_in)` 保持独立出口投影，互不挤压（[Exp 07](exp-07-iris-1c-v4-ablations-and-survey.md) 的 Stage 1 `V6_merge_out_proj` 强行合并两者直接惨败 `+90.6 PPL`，从反面实锤了双投影解耦的必要性）。
4. **`CausalSplitProjection` 严格 3 张量输出契约与命名零破坏**：
   - [`CausalSplitProjection.forward()`](../models/utils/causalKernelMixer.py#L3894) 始终严格返回 3 个张量 `(read_gate, write_gate, time_decay)`（开启 `use_cache=True` 时返回 `((read_gate, write_gate, time_decay), next_past)`）；模型骨干全部核心命名（`we`, `norm_after_embedding`, `block`, `norm_before_lm_head`, `lm_head`, `ln1`, `ln2`, `mixer`, `ffn`, `causalconv`, `read_conv`, `kernel_proj`, `ctx_proj`, `group_norm`, `out_proj`, `history_proj`, `retention_prior` 等）跨版本保持 100% 稳定。

---

## 二、统一实验口径与评测协议

所有 0.25B 主实验严格锁死同一套数据、种子、优化器与 FP32 评测协议（参见 [`train.py`](../train.py)、[`evaluate.py`](../evaluate.py) 与 [`evaluation/protocol.json`](../evaluation/protocol.json)）：

- **训练语料与超参**：SlimPajama `data-025b`（数据前缀 SHA-256 `8be0853792c27c1c...`），共 `250,085,376` tokens，`954` 步，`effective_batch = 256`，上下文 `T = 1024`，`seed = 2027`，`CountedMuon` + Warmup-Cosine，训练精度 `bf16_amp`（扫描与门控全程 FP32）。
- **主榜单评测（FP32）**：
  - **WikiText-2 `word_ppl`**：`62` 篇文档、`241,335` 词、`297` 窗口、`272,031` 目标 token，严格校验分词器与数组 SHA-256。
  - **SlimPajama Full Val `token_ppl`**：`slim_eval_shards3_4.npz`，`2,000` 窗口 × `1,023` = `2,046,000` 目标 token。
- **诊断分桶口径区分**：法医 MRI 脚本中的 `Slim200` 为上述验证集的前 `200` 个窗口（`204,600` 目标 token），用于与早期未跑满 2,000 窗口的模型做同窗口分层对比；文中所有表格均已明确区分 **Slim Full Val (2000w)** 与 **Slim200 (200w)**。

---

## 三、0.25B 全代际战绩总榜（Leaderboard）

| 模型版本 | Commit | 架构配置 | 参数量 | Last-20 Loss | Slim Full Val (2000w) ↓ | Slim200 (200w) ↓ | **WikiText-2 `word_ppl` ↓** | 对比 RWKV-7 native | 详述 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Iris SR (`split-readout`, Exclusive, seed 2026) | 历史基线 | 21L, 1 槽, FFN=2720(有 bias), 无 `ln0` | `147.23M` | — | — | — | `181.24` | `+66.18` | [Exp 01](exp-01-iris-v2-baseline.md) |
| Iris SR (`decay-aligned`, seed 2026 / 2027) | 历史基线 | 21L, 1 槽, 读 $\lambda_t S_{t-1}$ | `147.23M` | `4.2116` (2027) | — | — | `181.43` / `181.60` | `+66.54` (2027) | [Exp 01](exp-01-iris-v2-baseline.md) |
| Iris SR (`inclusive`, seed 2026 / 2027) | 历史基线 | 21L, 1 槽, 读 $S_t$ | `147.23M` | `4.2085` (2027) | — | — | `180.12` / `180.19` | `+65.13` (2027) | [Exp 01](exp-01-iris-v2-baseline.md) |
| **Iris-v2**（单槽重筑基线） | `e06890b` | 26L, 1 槽 `exp=2`, 4C SwiGLU=2048, `ln0`, RWKV-7 init | `149.16M` | `4.1455` | — | `47.14` | **`162.68`** | `+47.62` | [Exp 01](exp-01-iris-v2-baseline.md) |
| **Iris-1C**（64 槽首版） | `52911d1` | 26L, 64 槽 Softmax + `(1-w)` 覆写, `exp=1`, 4C=2048 | `148.54M` | `4.1420` | `58.71` | `47.09` | **`158.41`** | `+43.35` | [Exp 02](exp-02-iris-1c-multislot.md) |
| **Iris-1C-v2**（解耦 + 球面 L2） | `15fec1c` | 26L, 双卷积 + 带符号软单位球 L2 + 纯衰减 + Soft-RMSNorm | `148.59M` | `3.9396` | `46.87` | `38.85` | **`125.12`** | `+10.06` | [Exp 03](exp-03-iris-1c-v2-decoupled.md) |
| RWKV-7 `native`（核心对手基线） | 外部对照 | 36L, 原生 64×64 Householder 矩阵状态, 4C ReLU² | `149.95M` | `3.8647` | — | `35.95` | **`115.06`** | `0.00` | [Exp 01](exp-01-iris-v2-baseline.md) |
| RWKV-7 `native-query v2`（+5M 增强对照） | 外部对照 | 36L, 矩阵状态 + SR 查询 | `154.72M` | `3.8535` | — | — | `112.50` | `-2.56` | [Exp 01](exp-01-iris-v2-baseline.md) |
| **Iris-1C-v3 方案 1（纯 Mixer v3）** | `6d91fd2` | 26L, 4C=2048, 零均值 L2 + `beta` + `out_gate` + 写端 `value_first` | `147.84M` | `3.8117` | `41.16` | `34.27` | `106.64` | `-8.42` | [Exp 05](exp-05-iris-1c-v3-dual-plan.md) |
| **Iris-1C-v3 方案 2（34L 深化）** | `6d91fd2` | 34L, 8/3C=1344, 完整 Mixer v3（`5a6801c` / `b44a167` 兼容复测 `105.162056`） | `148.66M` | `3.8028` | `40.75` | `33.91` | `105.16` | `-9.90` | [Exp 05](exp-05-iris-1c-v3-dual-plan.md) |
| **Iris-1C-v4 方案 1（26L 破百）** | `b44a167` | 26L, 4C 渐变 `[1408..2688]`, 按头分层 `1..2048` + 融合槽擦除 + `vg64/og96` | **`147.91M`** | **`3.7466`** | **`38.49`** | — | **`99.13`** | **`-15.93`** | [Exp 08](exp-08-iris-1c-v4-025b-breakthrough.md) |
| **Iris-1C-v4 方案 2（34L 冠军）** | `b44a167` | 34L, 8/3C 渐变 `[896..1792]`, 按头分层 `1..2048` + 融合槽擦除 + `vg64/og96` | **`148.76M`** | **`3.7369`** | **`38.17`** | — | **`97.89`** | **`-17.17`** | [Exp 08](exp-08-iris-1c-v4-025b-breakthrough.md) |

> **工程效率里程碑（Commit `5a6801c` → `b44a167`）**：`5a6801c` 将单步吞吐推升至 `26L 60.9k / 34L 52.1k tok/s`（详见 [Exp 06](exp-06-a800-sram-fusion-batched-muon.md)）；`b44a167` 融合纯对角槽擦除核并引入 AMP 投射去重后，0.25B 完整 954 步实训 **v4-P1 (`26L, mb=44`) 仅耗时 `72.0 min`（`57,954 tok/s`, `+64.2%` vs v3）**，**v4-P2 (`34L, mb=40`) 仅耗时 `81.1 min`（`51,422 tok/s`, `+72.1%` vs v3，显存 `68.55 GiB` 反低于 v3）**，详见 [Exp 08](exp-08-iris-1c-v4-025b-breakthrough.md)。

---

## 四、瓶颈诊断 → 解决版本完整追溯矩阵（Master Traceability Table）

这张表按时间顺序记录了**每一个版本中通过法医级 MRI / 反事实消融定位出来的核心瓶颈**，以及它最终在哪个后续版本被解决（或当前在 `v4` 中的验证状态）：

| 编号 | 发现于 | 瓶颈与实测铁证症状 | 物理/工程根因 | 解决版本 / Commit | 解决后的量化验证证据 | 状态 |
| :--- | :---: | :--- | :--- | :---: | :--- | :---: |
| **B1** | [Exp 01](exp-01-iris-v2-baseline.md) (`e06890b`) | 1 槽 Iris-v2 新词反杀 RWKV-7（`6.084 vs 6.120`），但精确回想 `ind_exact` 落后 `+1.279`（`3.308 vs 2.029`）、`ind_rare` 差 9.3 倍（PPL `115.3 vs 12.4`），占总差距 `77.4%` | 1D 向量状态每层仅 `1,024` 维（比 RWKV-7 少 32×），每头仅 1 个标量衰减，所有历史揉成一锅“主题浓汤”，无法按 Key 寻址 | [Exp 02](exp-02-iris-1c-multislot.md) (`52911d1`) 起步，[Exp 03](exp-03-iris-1c-v2-decoupled.md) (`15fec1c`) 彻底打平 | 升级为 `H=8, M=64, D=64` 多槽状态 + 逐槽衰减：`ind_exact` 从 `3.308 → 3.014 (1C) → 2.032 (1C-v2)`，彻底追平 RWKV-7 `2.029`；[Exp 05](exp-05-iris-1c-v3-dual-plan.md) `v3` 进一步碾压至 `1.733` | **已彻底解决** |
| **B2** | [Exp 02](exp-02-iris-1c-multislot.md) (`52911d1`) | 64 槽严重“糊柜”：`slot_cos = 0.83–0.87`，有效秩 `S_erank` 仅 `1.86–2.45 / 64`，`auto_cos(dt=64) = 0.71–0.81` 比 1 槽还糊，单层 MQAR 死锁 `0.3%` | 三重锁死：① 读写共享 `causalconv`（99.3% 通道被锁在 `[t]`，写端拿不到 `[t-1]`）；② 全正数 Softmax 无法正负抵消；③ `W_read/W_write` 随机初始化余弦仅 `0.045` | [Exp 03](exp-03-iris-1c-v2-decoupled.md) (`15fec1c`) | 解耦 `causalconv([0,0,0.8,0.2])` 与 `read_conv([0,0,0,1])` + 带符号软单位球 L2 + `Ww.copy_(Wr)`：中层 `S_erank` 升至 `6.92`，WikiText 狂降 `-33.29 PPL`（`158.41 → 125.12`），`ind_rare` `4.190 → 2.538` | **已解决** |
| **B3** | [Exp 02](exp-02-iris-1c-multislot.md) (`52911d1`) | 远距复现 `d256-1023` 几乎零进步（`5.039 → 5.017`）；`no_overwrite_term` 反事实回想特异性仅 `0.95×` | `(1 - write_gate)` 在糊写下沦为“长记忆截肢器”，把长记忆槽半衰期 `tau_long` 从 `212–276` 腰斩 60% 到 `86–119`（`p90` `375 → 150`） | [Exp 03](exp-03-iris-1c-v2-decoupled.md) (`15fec1c`) | 移除 `(1 - write_gate)` 改用纯逐槽衰减：`tau_p90` 恢复至 `240–465`，`d256-1023` 从 `5.017 → 4.796`（追近 RWKV-7 `4.746`） | **已解决** |
| **B4** | [Exp 02](exp-02-iris-1c-multislot.md) (`52911d1`) | 先读后写下 `Slim200 pos 0-7` 亏 `+0.065`、`novel_all` 血亏 `+0.099`；读前 `rms(t=1)` 仅 `0.025` | 严格先读后写下空槽/Cache-Miss 信号极弱，无参硬 `RMSNorm(eps=1e-5)` 暴力除以 `0.025`，把底噪放大 **40 倍** | [Exp 03](exp-03-iris-1c-v2-decoupled.md) (`15fec1c`) | 升级为 `Soft-RMSNorm(eps=0.25, elementwise_affine=True)`：受控 Cache-Hit/Miss 实验 loss 降 31%（`0.270 → 0.186`），`MISS` 升至 `97.5%` | **已解决** |
| **B5** | [Exp 02](exp-02-iris-1c-multislot.md) (`52911d1`) | `kp_read/write/decay` 权重有效秩仅 `107 / 106 / 76`（远低于 `ctx_proj 461.5`） | `Muon` 对整块 `kernel_proj (1536×512)` 联合做 Newton-Schulz，且触发 $\sqrt{3}$ 缩放，三块梯度量级差 2.5× 互相挤压 | [Exp 03](exp-03-iris-1c-v2-decoupled.md) (`15fec1c`) | 新增 `gate_muon` 分块正交化（`muon_chunks=3`，v3 改为 `2`）：`kp_read/write` 有效秩从 `107/106` 飙升至 **`432 / 442`**（满秩率 85%+） | **已解决** |
| **B6** | [Exp 03](exp-03-iris-1c-v2-decoupled.md) (`15fec1c`) | 软单位球写模长锁死在 `0.64 ± 0.04`，停用词写得比生僻词还重（`0.647 > 0.635`）；标量读强门 `r_str` 锁死在 `0.60 ± 0.06` 且帮倒忙（去掉后 `ind_rare -0.075`） | 高维测度集中效应将方向向量模长固定在窄带，无法按 token 信息量开关写阀；标量读门粒度过粗 | [Exp 05](exp-05-iris-1c-v3-dual-plan.md) (`6d91fd2`) | 解耦过卷积独立写强门 `beta` + 低秩逐通道 `out_gate(rank=128)` 取代 `r_str`：深层 `beta` 自发演化出 **`rare/stop = 2.18×`**（`0.281 vs 0.129`），`std` 打开至 `0.19–0.31` | **已解决** |
| **B7** | [Exp 03](exp-03-iris-1c-v2-decoupled.md) (`15fec1c`) | 模糊复现 `fuzzy_rep` 占最后 10 PPL 差距的 **70.4%**；深层 `L25 S_erank` 塌缩至 `1.85`（`sv1=0.87`），读前幅值暴涨 32× 到 `4.82` | 槽路由缺少零均值中心化，全词共享直流偏置叠加停用词满写，在深层主力记忆层（`L18–L25`）形成秩-1 直流背景墙 | [Exp 05](exp-05-iris-1c-v3-dual-plan.md) (`6d91fd2`) | L2 归一前对 `write/read` 做零均值中心化（配合 `beta` + `out_gate`）：`S_erank` 飙升至 **`9.01 (P1) / 9.61 (P2)`**，`sv1` 从 `0.87` 骤降至 `0.16–0.23`，`fuzzy_rep_rare` 反超 RWKV-7 `-0.179` | **已解决** |
| **B8** | [Exp 03](exp-03-iris-1c-v2-decoupled.md) (`15fec1c`) | 首次新词 `novel_all` 占最后 10 PPL 差距的 **28.9%**（比 1 槽 v2 亏 `+0.087`）；深层 `ctx_erank` 跌至 `25.4`；`kp_decay` 占 `6.82M` 能量仅 13% | `kp_decay` 严重参数浪费 + 26L/4C SwiGLU 相对 36L RWKV-7 深度偏浅 + 深层无首层高保真字面词义直通 | [Exp 05](exp-05-iris-1c-v3-dual-plan.md) (`6d91fd2`) | `decay_lora_rank=64`（省 `-5.1M`）+ 仅写入端 `value_first (rank=32)` + 方案 2 改 `34L / 8÷3C`：`novel_all` 追平反超 RWKV-7（`6.1155 vs 6.1202`），`ind_rare` 暴降 `-0.474`，总 PPL 达 **`105.16`** | **已解决** |
| **B9** | [Exp 03](exp-03-iris-1c-v2-decoupled.md) (`15fec1c`) | 64 槽训练速度慢 55%（`8.00s/step`, `32.8k tok/s`），反向扫描独占 `2.03s/step`（59% 增量） | 串行 Triton 核在反向将 `64×64` 状态矩阵写入 HBM 重放，每步搬运 **`~1.75 TB`** 显存带宽；SM70 V100 块间扫描仅 64 CTA 导致 16 个 SM 空转 | [Exp 04](exp-04-chunkwise-triton-sm70-sm80.md) (`8421146`) | Chunkwise `BT=64/BS=16` 分块矩阵乘 + Stage 1/3 `32×32` 3D 网格拆分：A800 提速 `1.23×`（`43.5k`）、`-1.52 GiB`；V100 单层扫描提速 `1.87×`、26L 提速 `1.24×` | **已解决** |
| **B10** | [Exp 05](exp-05-iris-1c-v3-dual-plan.md) (`6d91fd2`) | v3 新增门控和 2× Muon 矩阵数吃掉 Chunkwise 提速（26L `35.3k / 59.8G`, 34L `29.9k / 68.8G`），Chunkwise 16 核仍反复读写 HBM `A/dA/g`；串行 Muon 发射 3.4 万个核且高矩阵未转置 | 未融合碎片 PyTorch 门控（每层 ~37 核）+ Chunkwise 16 核 HBM 往返 + 默认 `ieee` 未用 Tensor Core + `muon.py` 高矩阵算 `X @ X^T` 多算 4×–16,384× | [Exp 06](exp-06-a800-sram-fusion-batched-muon.md) (`5a6801c`) | 16→5 零 spill SRAM 核（零 HBM `A/dA`）+ SM80 `tf32` 自动路由 + 6 个确定性融合 Triton 核 + Batched Muon：26L **`60.9k tok/s (-9.72 GiB)`**，34L **`52.1k tok/s (-11.27 GiB)`**，优化器核数 `-97.9%` | **已解决** |
| **B11** | [Exp 05](exp-05-iris-1c-v3-dual-plan.md) (`6d91fd2`) | **v3 头号瓶颈**：单头内 64 槽 220× 能量悬崖（后 16 槽占 `85.3%` 读出能量，前 32 槽仅 `2.7%`），导致 `novel` 与 `ind` 零和内战；`pos>=16` 起 `novel_all` 倒输单槽 v2 `+0.031` | 每头内部都塞满 `tau = 1..512`，稳态能量正比于 $\tau_m / 2$，长程槽在点积里淹死短程槽；模型被迫自发掰弯个别头抗争 | [Exp 08](exp-08-iris-1c-v4-025b-breakthrough.md) (`b44a167`) | **按头分层窄带 `1..2048` 落地 0.25B**：`oct7` 占比从 `65.9%` 降至 `12.5%–19.6%`（除 L30 `41.1%`）；`novel_all` 暴降 `-0.074` 至 **`6.0413`**（反超 1 槽 v2 `-0.043`）；`novel_top20` 反超 RWKV-7（`2.592 vs 2.609`）；8-Key 寻针 26L 飙升至 **`84%/81%/22%`** | **已解决** |
| **B12** | [Exp 05](exp-05-iris-1c-v3-dual-plan.md) (`6d91fd2`) | 长程槽 `Slots 48–63` 动态衰减 `a_std` 仅 `0.0019–0.0022`（几乎锁死）；真实文档覆写胜率 `86.7%` 略输 RWKV-7 `87.2%`；4K 召回 `d513+` 断崖跃升（`2.31 → 3.36`） | Sigmoid 在长程先验 `prior ≈ +5.6` 处导数 $\sigma'(x)=a(1-a) \approx 0.0036$，梯度被压扁 **70 倍**；单换对数公式（Stage 1 `V3`）无效 | [Exp 08](exp-08-iris-1c-v4-025b-breakthrough.md) (`b44a167`) | **Triton 融合纯对角按槽选择性擦除落地 0.25B**：`a_stdL` 暴涨 **6×–91×**（`0.0137–0.1736`），`er_act = 8.2%–49.0%`；真实文档覆写 `v4-P1` 达 **`87.30%`** 首超 RWKV-7（`v4-P2` `87.12%`）；4K `d513-1024` 骤降 `-0.277`（`3.357 → 3.080`）、`d1025-2048` 降 `-0.241`（`3.932 → 3.691`） | **已解决** |
| **B13** | [Exp 05](exp-05-iris-1c-v3-dual-plan.md) (`6d91fd2`) | `K=4` 卷积撕裂（反事实 `conv_k2_only` 使 `novel +0.078`，但 `ind_rare -0.057`、`ow -0.069`） | 无 FFN/ctx 局部移位时，`causalconv` 既要靠 `t-1` 精确对齐键，又要靠 `t-3, t-2` 补语法 | [Exp 07](exp-07-iris-1c-v4-ablations-and-survey.md) / [Exp 08](exp-08-iris-1c-v4-025b-breakthrough.md) | 实测 `S2_1`（纯 Iris `K=4` 无 shift，`728.98`）正面击败 `S2_3`（`K=2` + RWKV shift，`730.92`）；落地按头分层后 `v4` 实现 `novel_top20` 与 `ind_rare` 双赢，**永久否决 RWKV token-shift** | **架构内化解 / 否决 shift** |
| **B14** | [Exp 05](exp-05-iris-1c-v3-dual-plan.md) (`6d91fd2`) | 跨 token 静态各向异性 `w_static_bias = 0.20–0.36`（个别头 `0.60–0.82`），随机 `rw_dot = +0.11~+0.27` | 零均值只消去了 `[1,...,1]` 常数轴，未消除非均匀静态锥体偏置 | [Exp 07](exp-07-iris-1c-v4-ablations-and-survey.md) | Stage 1 `V5` 加静态 `kernel_proj` 槽偏置被证伪（`+1.9 PPL`, `w_bias` 不降反升）；仍列为后续 `v5` 开放探索项 | **开放（`V5` 已证伪）** |
| **B15** | [Exp 05](exp-05-iris-1c-v3-dual-plan.md) (`6d91fd2`) | SVD 秩与参数 ROI 失衡：浅层 FFN `L00–05` 跳过仅损 `+0.086`（深层 `+0.237`），`value_gate(rank=32)` 满秩率 87–97%，`out_gate(rank=128)` 偏冗余 | 均匀 FFN 宽度配比 + 门控秩未按满秩率倾斜分配 | [Exp 08](exp-08-iris-1c-v4-025b-breakthrough.md) (`b44a167`) | 证伪 `V6`（`+90.6 PPL`）与 `B1`（`+1.99 PPL`）；**等参数浅窄深宽 FFN（`ffn_taper_ratio=1/3` 正交初始化）+ `vg64 / og96`** 协同 `B11/B12` 落地 0.25B，推动双方案打穿百点至 **`99.13 / 97.89`**（`ind_rare 1.917`、`Slim 38.17`） | **已解决** |

---

## 五、逐实验文档导航（Experiment Index）

| 序号 | 文档 | 覆盖 Commit | 核心主题与代表成果 |
| :---: | :--- | :---: | :--- |
| 01 | **[Exp 01: Iris-v2 单槽基线与深度归因](exp-01-iris-v2-baseline.md)** | `e06890b` | 修复 6 项底层缺陷 + 26L/4C SwiGLU/`ln0`/RWKV-7 init；WikiText-2 `181.60 → 162.68`；与 RWKV-7 (`115.06`) 对照锁定 1 槽回想瓶颈 (`ind_exact 3.308 vs 2.029`) |
| 02 | **[Exp 02: Iris-1C 64 槽门控覆写与法医诊断](exp-02-iris-1c-multislot.md)** | `52911d1` | 首版 64 槽 Softmax + `(1-w)` 覆写 + FP32 串行 Triton 扫描；WikiText-2 `158.41` / Slim `58.71`；MRI + MQAR 揭露共享卷积、正锥糊柜、长记腰斩、硬 RMSNorm 放大空槽 4 大瓶颈 |
| 03 | **[Exp 03: Iris-1C-v2 解耦卷积、球面 L2 与深层诊断](exp-03-iris-1c-v2-decoupled.md)** | `15fec1c` | 双卷积解耦 + 带符号软单位球 L2 + 纯衰减 + Soft-RMSNorm + `Ww=Wr` + 分块 Muon；WikiText-2 暴降 `-33.29` 至 **`125.12`**（Slim `46.87`），`ind_exact 2.032` 正面追平 RWKV-7；Zipfian 消融定位最后 10 PPL 根因并排除 `1-βw²` 与 RG-LRU |
| 04 | **[Exp 04: Chunkwise 分块 Triton 扫描与双卡验证 (SM70/SM80)](exp-04-chunkwise-triton-sm70-sm80.md)** | `8421146` | `BT=64/BS=16` 全负指数分块矩阵乘 + Stage 1/3 `32×32` 3D 网格 + `--allow-code-change` 安全续训；A800 提速 `1.23×`、V100 单层扫描提速 `1.87×`，双机 bit-exact 确定性通关 |
| 05 | **[Exp 05: Iris-1C-v3 双方案正面反超 RWKV-7 与 5 大新瓶颈](exp-05-iris-1c-v3-dual-plan.md)** | `6d91fd2` | 零均值 L2 + 过卷积 `beta` + 低秩衰减/输出门 + 写端 `value_first`；**方案 1 (`106.64`) / 方案 2 (`105.16`) 双双碾压 RWKV-7 (`115.06`)**；Suite A–D 揭露 220× 槽能量悬崖等 5 个新瓶颈 |
| 06 | **[Exp 06: A800 (SM80) SRAM 核融合与 Batched Muon](exp-06-a800-sram-fusion-batched-muon.md)** | `5a6801c` | 16→5 零 spill SRAM 扫描（零 HBM `A/dA`）+ SM80 `tf32`/`ieee` 自动路由 + 6 个融合 Triton 核 + Batched Muon；**26L `60.9k tok/s (-9.72 GiB)` / 34L `52.1k tok/s (-11.27 GiB)`**，真实评测与老点续训全过 |
| 07 | **[Exp 07: Iris-1C-v4 纯原生消融与 12 篇架构调研](exp-07-iris-1c-v4-ablations-and-survey.md)** | v4 消融（已定稿） | Stage 1 8 组单因子（证伪 `V6/V3/V5/V2`，`V1` `-43.2 PPL`）+ Stage 2 57.7M（纯原生 `S2_1` 赢带 shift 的 `S2_3`；`S2_4` 槽擦除 `-78.3 PPL`）+ Plan B（证伪 `B1`，**`B2` 浅窄深宽 + `vg64` 零增参打到 `706.27 / 198.91`, `-84.3 PPL` 锁死 `v4` 三件套**）+ 12 篇架构调研 + Max-Microbatch 压测 |
| 08 | **[Exp 08: Iris-1C-v4 双方案 0.25B 突破百点](exp-08-iris-1c-v4-025b-breakthrough.md)** | `b44a167` | 按头分层 `1..2048` + Triton 融合纯对角槽擦除 + 等参数渐变 FFN (`vg64/og96`)；**v4-P1 (`99.13 / 38.49`, `72.0m`, 8-Key `84%/81%`, 覆写 `87.30%`) 与 v4-P2 (`97.89 / 38.17`, `81.1m`, `-17.17` vs RWKV-7)** 双双打穿 100 PPL 大关 |

---

## 六、核心代码地图

- **模型定义与配置**：[`models/modeling_iris.py`](../models/modeling_iris.py)（`IrisConfig`, `layer_intermediate_sizes`, `Block`, `IrisForCausalLM`, `forward_hidden`, `_init_rwkv7_weights`）
- **核心混合器与 Triton 算子库**：[`models/utils/causalKernelMixer.py`](../models/utils/causalKernelMixer.py)（串行扫描、5 核 SRAM Chunkwise 扫描、6 组融合门控/擦除/卷积核、`CausalSplitProjection`, `Mixer`）
- **前馈网络与融合 SwiGLU**：[`models/utils/denseSwiGLU.py`](../models/utils/denseSwiGLU.py)（`_FusedSiLUMul`, `DenseSwiGLU`）
- **批量 Muon 与优化器分组**：[`training/muon.py`](../training/muon.py)（`_newton_schulz_batched`, `Muon`）、[`training/core.py`](../training/core.py)（`CountedMuon`, `make_optimizer`, `lr_at`, `micro_plan`）
- **训练与评测入口**：[`train.py`](../train.py)、[`training/engine.py`](../training/engine.py)、[`evaluate.py`](../evaluate.py)、[`evaluation/inputs.py`](../evaluation/inputs.py)、[`evaluation/protocol.json`](../evaluation/protocol.json)
