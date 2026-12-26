[← 返回总索引](README.md) | 上一篇：[← Exp 03: Iris-1C-v2 解耦卷积与球面 L2](exp-03-iris-1c-v2-decoupled.md) | 下一篇：[Exp 05: Iris-1C-v3 双方案正面反超 RWKV-7 →](exp-05-iris-1c-v3-dual-plan.md)

# Exp 04: Chunkwise 分块 FP32 Triton 多槽扫描（SM70/SM80 双卡验收）

- **对应 Commit**：`8421146`（`perf(mixer): chunkwise FP32 Triton multi-slot scan (SM70/SM80 3D grid) and safe --allow-code-change resume`，2026-12-25 23:12）
- **变更文件**：[`models/utils/causalKernelMixer.py`](../models/utils/causalKernelMixer.py)（`+1587 / -4`）、[`train.py`](../train.py)（`+47 / -17`，总计 `+1634 / -21`）
- **承接瓶颈**：[Exp 03 瓶颈 B9](exp-03-iris-1c-v2-decoupled.md#三工程速度体检定位串行扫描瓶颈瓶颈-b9)（串行 Triton 反向 `chunk_buf` 每步在 HBM 搬运 `~1.75 TB`，占 64 槽变慢增量的 59%）。
- **核心成果**：将 `T=1024` 步串行多槽扫描改造成 **`BT=64, BS=16` 全负指数分块矩阵乘（Chunkwise）Triton 算子**，并利用 Iris 纯对角独立性实现 Stage 1/3 `32×32` 3D 网格并行，同时适配 **A800 (SM80)** 与 **V100 (SM70, `gpu02`)**；新增安全 `--allow-code-change` 跨内核续训机制，实现 A800 整机提速 `1.23×`（`-1.52 GiB`）、V100 单层扫描提速 **`1.87×`** 且双机 7/7 张量 bit-for-bit 确定性通过。

---

## 一、算法架构与数值安全护栏

### 1. 为什么 Iris 能拆 3D 网格、RWKV-7 拆不了？

以 `T=1024, H=8, M=64, D=64, BT=64`（`NT=16` 块，每块 4 个 `16×16` 子块）为例：
- 在块间状态递推（Stage 1 `fwd_h` / Stage 3 `bwd_dh`）中，若只按 `(B × H,)` 发射线程块：
  - A800（108 SM, `B=32`）仅 `256` 块（第 3 波 68 个 SM 空转，利用率仅 ~79%）；
  - V100（80 SM, `B=8`）仅 `64` 块（**16 个 SM 彻底空转 0%！**）。
- RWKV-7 的 Householder 擦除 $(S k) k^\top$ 将 64 列全耦合死了无法切片；而 **Iris 多槽是纯对角衰减，64×64 状态矩阵的每个 `(32×32)` 子块之间 100% 独立**！将 Stage 1/3 升级为 3D 网格 `(cdiv(M, 32), cdiv(D, 32), B*H)` 后，线程块数直接翻 **4 倍**（A800 `1,024` 块、V100 `256` 块，0 空转），且每 CTA 寄存器与共享内存降至 1/4，完美规避 V100 96 KB/SM SRAM 溢出。

### 2. 全负指数防溢出与双模式（RBW / RAW）精确分解

- 对每块计算单调非增的对数累积衰减 $g_c = \operatorname{cumsum}(\log_2 a_c) \le 0$（$a_c \in (0, 1]$）：
  - **所有 `tl.exp2(...)` 调用的指数严格 $\le 0$**（包括跨块项 `g_end - g_c` / `g_end`、非对角 `16×16` 子块参考点分裂 `g_rhi - g_ref` 与 `g_ref - g_wlo`、以及对角因果子块 `g_read_i - g_p`），从数学上杜绝任意长度 $T$ 下的指数上溢；
  - 严格同时支持 `read_before_write=True`（因果掩码 $j < i$，$g_{\text{read}}(0) = 0$）与 `read_before_write=False`（因果掩码 $j \le i$，$g_{\text{read}}(i) = g_i$），块内 3 个非对角 `16×16` 块 + 4 个对角 `16×16` 块无重叠划分下三角；
  - 反向 `grad_a`（`_chunk_bwd_da_kernel`）从块尾 FP64 累加器 $\text{acc} = \sum_d H_{c+1} \cdot dH_{c+1}$ 出发逆推（RBW：`acc -= w*dw; da = acc/a; acc += r*dr`；RAW：`acc += r*dr - w*dw; da = acc/a`），避免 FP32 灾难性抵消；
  - **自动安全回退与跨卡精度保护**：默认精度 `"ieee"`（SM < 8.0 自动将 `tf32/tf32x3` 降级为 `"ieee"`）；`strict_positive_decay=False` 时遇到 $a \le 10^{-4}$（含 $a=0$）、$a > 1$、`NaN` 或 $T < 32$ 自动回退至串行 `_TritonMultiSlotScan`；`Mixer.forward` 中 $a = \sigma(\cdot) \in (0, 1)$ 走 `strict_positive_decay=True` 且 $\sigma'(x) = a(1-a)$ 精确抵消 `/ a`；全核 **0 处 `tl.atomic_add`**，天然确定性。

### 3. [`train.py`](../train.py) 安全 `--allow-code-change` 跨内核续训

- 默认 `False`（维持原有严格全字段 `saved_policy == p` 校验）；该标志故意不写入 `policy` 字典以兼容升级前存盘的旧检查点；
- 开启 `--allow-code-change` 后**仅放行 `"source"` 哈希差异**，依然严格锁死 `config`、`parameters`、`initial_sha256`、`prefix_manifest`、`optimizer`、`steps`、`warmup_steps`、`effective_batch`、`microbatch`、`seed` 等全部训练契约，并将实际变更的源文件列表写入 `run.json` 的 `resumed_from_source_diff` 字段。

---

## 二、Agent 2 双机独立验收实测（`8818` A800 SM80 + `gpu02` V100 SM70）

> 验收结论：**`VERDICT: PASS`**（零缺陷）。环境：`8818` NVIDIA A800 80GB（PyTorch `2.9.1+cu128`, Triton `3.5.1`）与 `gpu02` Tesla V100-SXM2 32GB（PyTorch `2.6.0+cu124`, Triton `3.2.0`）。

### 1. 核心数值精度、边界条件与确定性测试（Chunkwise `ieee` vs PyTorch FP32 参考 / 串行核）

| 测试场景 | 形状 `(B, T, H, M, D)` | A800 max abs vs Ref | A800 vs Seq | V100 max abs vs Ref | V100 vs Seq | 状态 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `T=1` / `T=17`（串行回退，非 2 次幂） | `(2, 17, 4, 19, 29)` | `1.91e-06` | `0.00e+00` | `1.91e-06` | `0.00e+00` | PASS |
| `T=32`（最小块，`M<16, D<16`） | `(2, 32, 4, 7, 11)` | `6.20e-06` | `6.20e-06` | `6.20e-06` | `6.20e-06` | PASS |
| `T=64`（单块，Iris 标准维） | `(2, 64, 8, 64, 64)` | `5.72e-05` | `5.82e-05` | `5.72e-05` | `5.82e-05` | PASS |
| `T=65` / `T=129`（尾块补零填充） | `(2, 129, 8, 64, 64)` | `4.58e-05` | `4.58e-05` | `4.58e-05` | `4.58e-05` | PASS |
| `T=1024`（Iris-1C-v2 标准规格） | `(2, 1024, 8, 64, 64)` | `3.81e-05` | `3.81e-05` | `3.81e-05` | `3.81e-05` | PASS |
| 极限维度 `M=128, D=128` | `(1, 129, 2, 128, 128)` | `4.77e-05` | `4.77e-05` | `4.77e-05` | `4.77e-05` | PASS |
| `a == 0.0` / `a > 1.0`（安全回退） | `(2, 129, 4, 64, 64)` | `3.81e-06` | `0.00e+00` | `3.81e-06` | `0.00e+00` | PASS |
| `grad_final=None` / `grad_y=None` / 非连续 | `(2, 129, 8, 64, 64)` | `<= 2.67e-05` | `<= 2.67e-05` | `<= 2.67e-05` | `<= 2.67e-05` | PASS |
| **3 次重复确定性（全部 7 输出/梯度，RBW 1/0）** | `(2, 1024, 8, 64, 64)` | **`torch.equal` (7/7)** | — | **`torch.equal` (7/7)** | — | **PASS** |

- **极端衰减 FP64 真值核对**：$a \in [0.9995, 0.99995], T=1024$ 相对误差 **`7.30e-7`**；真实 `Mixer` 尺度下 $a \in [0.004, 0.006]$ 最大绝对误差 **`6.12e-6`**；极端 `sigmoid` logit $\in [-25, +10]$ 下 `d_logit` 最大误差 **`1.48e-5`**（零 NaN/Inf）。

### 2. 端到端 26L 校验与 `--allow-code-change` 跨内核续训验证（`8818` A800）

- 26L 严格因果性 `0.0`；增量缓存（`65+64+1` 与 `125+5×1`）误差 `<= 8.38e-9`；BF16 AMP 重算 `0/6` 层误差 `0.0`；Chunkwise vs 串行 26L `loss_diff = 0.00e+00`；
- 4 步连续 vs `checkpoint-2` 续训：步 3/4 `loss_diff = 0.0`、`grad_diff = 0.0`、全部 `396/396` 张量 bit-exact；
- **防篡改安全验证**：无 `--allow-code-change` 时篡改 `source` 被 `ValueError` 拒绝；开启后放行 `source` 并记录 `resumed_from_source_diff`，但篡改 `seed` / `config` / `optimizer+prefix_manifest` 全部被严格拒绝；
- **跨内核真实续训（串行 `checkpoint-2` → Chunkwise + `--allow-code-change`）**：步 3 与步 4 **`loss_diff = 0.00e+00`**（`grad_diff <= 3.00e-5`），单步吞吐当场从 `28,547 → 33,713 tok/s (+18.1%)`，峰值显存 `53.62 → 52.11 GiB (-1.51 GiB)`。

### 3. 双卡速度与显存实测汇总

| GPU 平台 | 负载配置 | 旧串行 Triton | 新 Chunkwise (`ieee`) | 提速倍数 | 显存变化 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **A800 80GB (`8818`, SM80)** | 26L Iris-1C-v2（`mb=32, T=1024`, BF16 AMP, `rc=0`） | `923.8 ms` (`35,471 tok/s`, `56.17 GiB`) | **`752.6 ms` (`43,537 tok/s`, `54.65 GiB`)** | **`1.23×`** | **`-1.52 GiB`** |
| **A800 80GB (`8818`, SM80)** | 完整 `train.py` Step 4（`eb=64, mb=32, T=1024`） | `28,547 tok/s` (`53.62 GiB`) | **`33,713 tok/s` (`52.11 GiB`)** | **`1.18×`** | **`-1.51 GiB`** |
| **V100 32GB (`gpu02`, SM70)** | 单层 Scan（`B=8, T=1024, H=8, M=64, D=64`） | `6.67 ms` (`0.31 GiB`) | **`3.56 ms` (`0.22 GiB`)** | **`1.87×`** | **`-0.09 GiB`** |
| **V100 32GB (`gpu02`, SM70)** | 26L Iris-1C-v2（`B=8, T=1024`, FP16 AMP） | `450.6 ms` (`18,180 tok/s`, `14.26 GiB`) | **`362.4 ms` (`22,604 tok/s`, `13.89 GiB`)** | **`1.24×`** | **`-0.37 GiB`** |

---

## 三、遗留工程优化空间

本版 Chunkwise 为追求零误差快速验证，拆分成了 `5 fwd + 11 bwd = 16` 个独立 Triton 核（仍需在 HBM 分配并读写中间矩阵 `A / dA / g`），且默认跑 `ieee` FP32 CUDA 核而非 SM80 Tensor Core。这些工程债在完成 **[Exp 05: Iris-1C-v3](exp-05-iris-1c-v3-dual-plan.md)** 架构冲榜验证后，于 **[Exp 06: A800 SRAM 核融合与 Batched Muon](exp-06-a800-sram-fusion-batched-muon.md)** 中一次性彻底打穿。
