[← 返回总索引](README.md) | 上一篇：[← Exp 02: Iris-1C 64 槽门控覆写](exp-02-iris-1c-multislot.md) | 下一篇：[Exp 04: Chunkwise 分块 Triton 扫描 (SM70/SM80) →](exp-04-chunkwise-triton-sm70-sm80.md)

# Exp 03: Iris-1C-v2 解耦卷积、带符号球面 L2 与深层诊断

- **对应 Commit**：`15fec1c`（`feat(mixer): Iris-1C-v2 strict read-before-write decoupled conv, signed unit-ball L2 routing, Soft-RMSNorm, and chunked gate Muon`，2026-12-25 21:04）
- **变更文件**：[`models/modeling_iris.py`](../models/modeling_iris.py)、[`models/utils/causalKernelMixer.py`](../models/utils/causalKernelMixer.py)、[`training/muon.py`](../training/muon.py)、[`training/core.py`](../training/core.py)、[`train.py`](../train.py)（5 个文件，`+169 / -54`，**Triton 内核 0 改动**）
- **承接瓶颈**：1 对 1 精准手术解决 [Exp 02 的 B2–B5](exp-02-iris-1c-multislot.md#三法医级-mri-与反事实解剖挖出-4-大核心瓶颈b2b5)。
- **核心里程碑**：0.25B WikiText-2 从 `158.41` 暴降 **`-33.29 PPL`** 至 **`125.12`**（SlimPajama Full Val 从 `58.71` 暴降 **`-11.84`** 至 **`46.87`**）；**26 层纯先读后写对角多槽在精确双词回想上已完全追平 36 层 RWKV-7（`ind_exact 2.032 vs 2.029`）！** 随后法医 MRI + 13 组 Zipfian 因子消融彻底揭开最后 `10.06` PPL 的全部病根（B6–B8）并定位工程速度瓶颈（B9）。

---

## 一、5 项精准手术（100% 严格 `read_before_write=True` · 零 Triton 重写）

控制总参几乎不变（配比 A：`26L, C=512, H=8, M=64, D=64, FFN=2048` → **`148,591,744`** 参数，仅增 `+55K`），直接复用 Exp 02 的 FP32 Triton 扫描核：

| 对应病根 | 精准改造内容 | 代码位置 |
| :---: | :--- | :--- |
| **B2** | **读写因果卷积解耦**：保留 `causalconv` 专供 `write/decay` 并初始化为 `[0, 0, 0.8, 0.2]`（主看前词 `t-1`）；新增极轻量 `read_conv`（`+53K`）专供 `read` 并保持脉冲初始化 `[0, 0, 0, 1]`（主看当前词 `t`）；**两者共享同一份 `(B, C, K-1)` 推理缓存**，并通过零拷贝切片视图调用 `kernel_proj.weight` | [`causalKernelMixer.py`](../models/utils/causalKernelMixer.py) |
| **B2** | **带符号软单位球 L2 路由（FP32）**：写门 `write_gate = wg / sqrt(||wg||² + M)`（模长严格 `< 1`，初始 `0.62–0.72` 零饱和，支持正负相消正交寻址）；读门 `read_weights = F.normalize(rg, dim=-1, eps=1e-5)` 配合光滑强度门 `read_strength = sqrt((rms² + 1e-8) / (rms² + 1))` | [`causalKernelMixer.py`](../models/utils/causalKernelMixer.py) |
| **B2** | **读写同源正交初始化**：`_init_rwkv7_weights` 将 `kernel_proj` 的 `(Wr, Ww, Wd)` 初始化为 `Wr` 正交 `gain=1.0`、**`Ww.copy_(Wr)` 位级对齐**、`Wd` 正交 `gain=0.1`（消灭前 400 步慢热空转） | [`modeling_iris.py#L381`](../models/modeling_iris.py#L381) |
| **B3** | **纯逐槽衰减**：彻底移除 `(1 - write_gate)` 截肢项，恢复纯 `time_decay = sigmoid(td + retention_prior)` | [`causalKernelMixer.py`](../models/utils/causalKernelMixer.py) |
| **B4** | **Soft-RMSNorm**：`group_norm` 升级为 `RMSNorm(head_dim, eps=0.25, elementwise_affine=True)`，保护先读后写下的空槽/Cache-Miss 不被放大 40 倍且 `t=0` 零态梯度光滑无 NaN | [`modeling_iris.py#L110`](../models/modeling_iris.py#L110), [`causalKernelMixer.py#L4020`](../models/utils/causalKernelMixer.py#L4020) |
| **B5** | **分块门控 Muon（`muon_chunks=3`）**：[`training/muon.py`](../training/muon.py) 对 `kernel_proj (1536×512)` 切分为 3 个 `(512, 512)` 块各自独立做 Newton-Schulz 正交化（4 组优化器：`hidden_muon=156 / gate_muon=26 / local_muon=52 / adamw=161`，共 395 张量） | [`training/muon.py`](../training/muon.py), [`training/core.py`](../training/core.py#L34) |

- **Agent 2 真机验收（`8819` A800，VERDICT: PASS）**：带符号 `w/r` 下 Triton vs PyTorch FP32 误差 `<= 3.81e-6`，100% 确定性；26L 因果误差 `0.0`，增量 cache 误差 `7.10e-9`；BF16 AMP 重算 `0/6` 层 `0.0`；全零 `kernel_proj` 零 NaN；分块 `gate_muon(chunks=3)` 与 3 个独立矩阵更新误差 `0.0`；4 步 vs `checkpoint-2` 续训 396/396 张量 `bit_exact=True`。

---

## 二、0.25B 里程碑战绩：精确回想正面追平 RWKV-7！

| 模型（全对齐 `data-025b`, `seed=2027`） | 层数 / 参数量 | 末 20 步 Loss | Slim Full Val (2000w) | Slim200 (200w) | **WikiText-2 `word_ppl`** | 相对 Iris-1C / v2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Iris-v2（1 槽） | 26L / `149.16M` | `4.1455` | — | `47.14` | `162.68` | — |
| Iris-1C（64 槽首版） | 26L / `148.54M` | `4.1420` | `58.71` | `47.09` | `158.41` | `-4.27` vs v2 |
| **Iris-1C-v2（`15fec1c`）** | **26L / `148.59M`** | **`3.9396`** | **`46.87` (`-11.84`)** | **`38.85`** | **`125.12`** (`125.1185`) | **`-33.29` vs 1C / `-37.56` vs v2** |
| RWKV-7 `native` | 36L / `149.95M` | `3.8647` | — | `35.95` | `115.06` | `-47.62` vs v2 |

### 互斥三分误差总账（WikiText-2 完整 272,031 targets）：最后 `10.06` PPL 输在哪？

| 互斥 Token 类别 | 占比 | Iris-v2 (`162.68`) | Iris-1C (`158.41`) | **Iris-1C-v2 (`125.12`)** | RWKV-7 (`115.06`) | 1C-v2 vs RWKV-7 | **占最后 10 PPL 比例** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. 精确双词回想 `ind_exact`** | `20.0%` | `3.3078` | `3.0141` | **`2.0316` (PPL `7.63`)** | `2.0290` (PPL `7.61`) | **`+0.0026`** | **`0.7%`（已打平！）** |
| └─ 生僻词精确回想 `ind_rare(>100)` | `10.6%` | `4.7474` | `4.1898` | **`2.5381` (PPL `12.66`)** | `2.5145` (PPL `12.36`) | `+0.0236` | 消灭了 **98.9%** 的回想差距 |
| **2. 模糊/跨语境复现 `fuzzy_rep`** | `37.4%` | `3.3837` | — | **`3.3452`** (`>100`: `5.6847`) | **`3.2055`** (`>100`: `5.3667`) | **`+0.1397` (`+0.318`!)** | **`70.4%`（第一短板！）** |
| **3. 首次出现新词 `novel_all`** | `42.5%` | **`6.0838`** | `6.1587` | `6.1708` | `6.1202` | **`+0.0506`**（比 v2 亏 `+0.087`） | **`28.9%`（第二短板！）** |

> 同时，Exp 02 的 4 项修复在内部体检中全部兑现：`w_conv` 稳稳锁在 `t-1 = 0.81`、`r_conv` 锁在 `t = 0.88`（反事实 `no_write_conv_past` 暴涨 `+0.898` / `ind_r +3.405`）；中层 `S_erank` 涨 3 倍至 `6.92`（`L06 auto_cos(64)` 骤降至 `0.05`）；`kp_read/write` 权重有效秩从 `107/106` 飙升至 **`432.1 / 442.2`**；`d256-1023` 从 `5.017` 降至 **`4.796`**。

---

## 三、工程速度体检：定位串行扫描瓶颈（瓶颈 B9）

训练中实测 `Iris-1C-v2` 耗时 `8.00s/step`（`32.8k tok/s`，全程 `127 min`，峰值显存 `53.65 GiB`），比 1 槽 `Iris-v2`（`5.15s/step`, `50.9k tok/s`）慢 `+2.85s/step`。在 `8818` A800 上做毫秒级分段剖析：

| 环节（每步 8 个 microbatch, `B=32, T=1024`） | Iris-v2 (1 槽) | **Iris-1C-v2 (64 槽)** | 增量 | 占变慢比例 |
| :--- | :---: | :---: | :---: | :---: |
| 64 槽 Scan 前向 | ~`0.19 s` | **`0.83 s`** | `+0.64 s` | `23%` |
| **64 槽 Scan 反向（最大头！）** | ~`0.38 s` | **`2.03 s`** | **`+1.65 s`** | **`59%`** |
| 其余算子（`read_conv`、2× `F.linear`、L2/Soft-RMSNorm） | `4.03 s` | `4.53 s` | `+0.50 s` | `18%` |
| 优化器步（分块 Muon + AdamW） | `0.34 s` | `0.36 s` | `+0.02 s` | `< 1%` |

- **根因（瓶颈 B9）**：反向串行重放将 `64×64` 矩阵通过 `chunk_buf` 在 HBM 反复读写，**每步优化搬运 `~1.75 TB` 显存数据**，几乎打满 A800 显存带宽。这直接催生了 **[Exp 04: Chunkwise 分块矩阵乘 Triton 算子](exp-04-chunkwise-triton-sm70-sm80.md)**。

---

## 四、法医 MRI 揭露最后 `10.06` PPL 的 3 大深层瓶颈（B6–B8）

对 `Iris-1C-v2 @ 954` 进行 6 维深层体检与 9 项反事实消融，精确定位出丢掉 `fuzzy_rep (70.4%)` 与 `novel_all (28.9%)` 的 3 大病根：

1. **瓶颈 B6（测度集中失明：`||w||` 与 `r_str` 锁死，停用词反压生僻词）**：
   - 软单位球模长被 64 维测度集中锁死在 `||w|| = 0.64 ± 0.04`：所有层中**停用词写入模长均大于生僻词**（如 L12 `stop=0.640 > rare=0.629`，L25 `stop=0.647 > rare=0.635`），停用词持续向 64 槽灌入噪声；
   - 标量读强门 `r_str` 锁死在 `0.60 ± 0.06`（新词 `0.638 > 回想 0.625`），反事实消融 `no_read_strength` 将其冻成常数后，**生僻回想 `ind_rare` 居然反而变好 `-0.0753`！**
2. **瓶颈 B7（缺少槽零均值中心化，引发深层秩-1 直流塌缩）**：
   - 路由向量存在明显公共偏置（`w_cos = 0.23–0.49`），叠加停用词满写，在深层 `L18 → L25` 相干叠加：
     - `L25` 读前状态幅值从 `t=1` 的 `0.15` 暴涨 **32 倍**至 `t=512` 的 `4.82`，自相关 `auto_cos(64)` 回升至 `0.70`；
     - **`S_erank` 从中层 L12 的 `6.92` 一路塌缩回 L25 的 `1.85`（`sv1 = 0.874`，87% 能量被一条垃圾直流方向吞噬！）**，而 RWKV-7 深层稳在 `13.9–14.8`（`sv1=0.30`）；
     - 反事实 `skip_late_mixer` 证明 **`L18–L25` Mixer 正是 `fuzzy_rep_rare` 的绝对主力（跳过暴跌 `+0.941`，是新词 `+0.238` 的 4 倍）**——主力记忆层秩塌缩到 `1.85` 直接造成 70.4% 差距。
3. **瓶颈 B8（深层 `ctx` 语义漂移 + `kp_decay` 秩浪费 + 深度吃亏）**：
   - 深层 `ctx_erank` 跌至 `25.4`（RWKV-7 `v_erank = 31.5–33.7`），缺乏高保真字面词义；
   - `kp_decay (512×512)` 占 `6.82M` 参数，Frobenius 范数却仅 `7.07`（能量只有 `kp_read 19.04` 的 **13%**，`erank=214.8`），改低秩 `512→64→512` 可白省 `5.1M`；
   - 26L 4C SwiGLU（`3.15M/层`）比 36L 4C ReLU²（`2.10M/层`）少 10 层，反事实 `skip_late_ffn` 对新词影响（`+0.663`）是 Mixer 的 **2.8 倍**。

---

## 五、Zipfian 偏斜噪声、覆写与拒识因子消融（13 组实测，证伪两条路线）

为避免在 0.25B 上盲改，在 `8818` 构造严格 `read_before_write=True` 的 **3 层高压 Zipfian 基准**（`T=384`，背景 70% 为 16 个高频停用词强直流偏置，穿插 24 组 KV + 12 组中途覆写 + 12 组未见拒识），交叉验证全部候选设计：

| 变体（严格 `read_before_write=True`） | 零均值 `cent` | 独立写门 `beta` | 逐通道 `ogate` | 首层 `v_first` | Loss ↓ | 保留 `KEEP` | 覆写 `OW` | 拒识 `MISS` | 结论 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `1c_v2_base`（现状） | — | — | — | — | `4.255` | `0.0%` | `0.0%` | `100.0%` | 被 70% 停用词直流彻底淹没 |
| `beta_ogate`（无中心化） | — | ✅ | ✅ | — | `4.228` | `0.0%` | `0.0%` | `100.0%` | 缺 `cent` 必崩 |
| `cent_only` / `cent_beta`（无输出门） | ✅ | — / ✅ | — | — | `4.256` / `4.254` | `0.0%` | `0.0%` | `100.0%` | 缺 `ogate` 必崩 |
| **`cent_ogate`** | ✅ | — | ✅ | — | **`0.499`** | **`80.9%`** | **`79.7%`** | `95.7%` | **`cent + ogate` 是缺一不可的协同开关！** |
| **`cent_beta_ogate`** | ✅ | ✅ | ✅ | — | **`0.086`** | **`96.2%`** | **`98.7%`** | `98.2%` | 叠 `beta` Loss 再砍 **5.8×** |
| **`cent_beta_ogate_vfirst`** | ✅ | ✅ | ✅ | ✅ | **`0.072`** | **`97.3%`** | **`98.7%`** | **`99.1%`** | 满配最优，Loss 再降 16% |
| ❌ **`beta_ogate_rglru`（RG-LRU $\sqrt{1-a^2}$）** | — | ✅ | ✅ | — | **`4.250`** | **`0.0%`** | **`0.0%`** | `100.0%` | **当场证伪排除** |
| ❌ **`beta_ogate_diagdelta` / `cent_beta_ogate_diagdelta`（朴素 $1-\beta w^2$）** | — / ✅ | ✅ | ✅ | — | **`4.240` / `4.256`** | **`0.0%`** | **`0.0%`** | `100.0%` | **当场证伪排除**（盲目扣减破坏长程保留） |

### 细节定型消融（3 组，`task-754`）
- **`beta` 吃过卷积 `write_hidden` vs 原始 `u`**：`beta_hw_writeval`（Loss **`0.088`**, `KEEP 96.4% / OW 98.8% / MISS 98.7%`）以 **3.5 倍 Loss 优势**碾压 `beta_u_writeval`（Loss `0.310`, `86.6% / 90.0%`）——判断“值不值得写”需要看卷积后的局部词边界。
- **`value_first` 仅融写入端 `write_val` vs 同时混入内容直通**：`beta_hw_writeval`（`0.088`）明显优于 `beta_hw_blend_both`（`0.131`, `94.8% / 98.2%`）——深层 `out_proj(SiLU(ctx))` 必须保留高阶语义，只有写入槽位的 `write_val` 需要混入第 0 层原词字面值。

由此敲定了 **[Exp 04](exp-04-chunkwise-triton-sm70-sm80.md)**（Chunkwise 加速）与 **[Exp 05](exp-05-iris-1c-v3-dual-plan.md)**（Iris-1C-v3 双方案冲榜）的完整蓝图。
