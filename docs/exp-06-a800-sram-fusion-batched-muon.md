[← 返回总索引](README.md) | 上一篇：[← Exp 05: Iris-1C-v3 双方案正面反超 RWKV-7](exp-05-iris-1c-v3-dual-plan.md) | 下一篇：[Exp 07: Iris-1C-v4 纯原生消融与 12 篇架构调研 →](exp-07-iris-1c-v4-ablations-and-survey.md)

# Exp 06: A800 (SM80) 全栈 SRAM 核融合与 Batched Muon

- **对应 Commit**：`5a6801c`（`Optimize A800 training: SRAM chunkwise scan, fused Triton gates/conv/SwiGLU, and batched Muon`，2026-12-26 11:15）
- **变更文件（仅 3 个文件，零模块/变量改名，严格保持 3 张量输出，0 处 `tl.atomic_add`）**：
  - [`models/utils/causalKernelMixer.py`](../models/utils/causalKernelMixer.py)（`+2387 / -1105` 总计 3 个文件变动）
  - [`models/utils/denseSwiGLU.py`](../models/utils/denseSwiGLU.py)
  - [`training/muon.py`](../training/muon.py)
- **承接瓶颈**：[Exp 05 瓶颈 B10](exp-05-iris-1c-v3-dual-plan.md#附工程速度债瓶颈-b10)（Chunkwise 16 核反复读写 HBM `A/dA/g` + 未融合 PyTorch 门控每层 ~37 核 + 串行 Muon 发射 3.4 万个核且高矩阵未转置）。
- **核心成果**：在严格保持评测等价（WikiText-2 `105.162057` vs `105.162051`，差 `5.69e-6`）和训练确定性（4 步 vs 2+2 续训 `0.0` 位级一致）的前提下：
  - **方案 1（26L / 4C）**：`36,851 → 60,916 tok/s`（**`1.65× / +65.3%`**），峰值显存 **`59.25 → 49.53 GiB (-9.72 GiB)`**；
  - **方案 2（34L / 8÷3C）**：`30,359 → 52,067 tok/s`（**`1.72× / +71.5%`**），峰值显存 **`68.23 → 56.96 GiB (-11.27 GiB)`**；
  - 一次完整 0.25B 训练耗时：26L 从 `118 min → ~68 min`，34L 从 `139 min → ~80 min`（且与 **A100 80GB (GA100 SM80)** 100% 零改动通用）。

---

## 一、三大工程重构模块详解

### 模块一：Chunkwise 扫描重构（16 核 → 5 个零 spill 的片上 SRAM 核）

代码位于 [`models/utils/causalKernelMixer.py`](../models/utils/causalKernelMixer.py#L308-L1509)：

1. **`A` / `dA` 与跨层 `g` 全部零 HBM 落盘**：
   - 前向 2 核：`_chunk_fwd_h_fused_kernel`（L308，合并 `log2_cumsum` + 块间状态递推）+ `_chunk_fwd_o_sram_kernel`（L396，FlashAttention 式片上流式计算 `16×16` 子块 $A_{pq}$，生于寄存器、死于寄存器）；
   - 反向 3 核：`_chunk_bwd_dh_kernel`（L664，内联重算 `g_c`，`_TritonChunkMultiSlotScan` 仅跨层保存 6 个张量 `(a_pad, w_pad, r_pad, v_pad, h_ckpt, final_state)`）+ `_chunk_bwd_dqkv_sram_kernel`（L762，统一 `(12, NT, B*H)` 网格复用 L2 片上算 $A_{pq}, dA_{pq}$ 并写出 `dv/dr/dw`）+ `_chunk_bwd_da_kernel`（L1436，FP64 逆推计算 `da`）；
   - **真机显存铁证（`B=32, T=1024, H=8, M=64, D=64`）**：前向结束保留显存 **`131.9 MiB`**，精确等于理论 `y + h_ckpt + final_state = 132 MiB`（前向峰值 `196.0 MiB` = 保留 + 瞬态 `64 MiB g`），证明 `A` 真正零 HBM 分配且 `g` 零跨层滞留。
2. **基于实测的 5 核调优取舍（拒绝盲目过度融合）**：
   - 原计划将 `dqkv` 与 `da` 硬合并为 1 个反向核，实测寄存器飙至 `240–255`（occupancy 跌至 `12.5%`，耗时 `4.63 ms`）；拆出轻量的 `_chunk_bwd_da_kernel`（`0.423 ms`）后，总反向耗时从 `4.63 ms` 骤降至 **`2.25 ms`（提速 `2.06×`，34L 每步省 ~650 ms）**；
   - **SM80 编译寄存器审计（Triton 3.6.0）**：全部 17 个 Triton 核均实现 **`0` register spills**（5 个 Chunkwise 核分别用 `168/48, 125/80, 128, 128, 106` regs；其余 12 个融合核全部 `24–80` regs）。
3. **SM80 `tf32` / `ieee` 自动精度路由（[`_resolve_chunk_dot_precision`](../models/utils/causalKernelMixer.py#L2204)）**：
   - 默认 `"auto"`：在 CUDA `autocast`（BF16 AMP 训练）中于 SM >= 8.0 自动走 **`tf32` Tensor Core**（156 TFLOPS，10-bit 尾数 + FP32 累加，`g / exp2 / H / da` 全程 FP32/FP64）；在非 autocast（FP32 评测）或 SM < 8.0 自动回退严格 **`ieee`**。

### 模块二：6 个确定性融合 Triton 核（每层 ~37 个 PyTorch 核 → 6 个核）

全部采用块局部归约（0 处 `atomic_add`），支持任意非连续输入、部分 `requires_grad` 与 `B=0` 边界：

| 融合核 / Autograd 类 | 代码位置 | 替代逻辑与收益 |
| :--- | :--- | :--- |
| `_fused_dual_causal_conv1d` | [`causalKernelMixer.py#L2621`](../models/utils/causalKernelMixer.py#L2621) | 原生 `(B, T, C)` 读写，零 `F.pad`/3×`transpose`，支持 `use_cache=True`（**实测快 `5.61×`**） |
| `_fused_centered_l2_beta` | [`causalKernelMixer.py#L2721`](../models/utils/causalKernelMixer.py#L2721) | 融合 FP32 去均值 + L2 归一 + `sigmoid(beta)` 相乘（含 `||c|| <= 1e-5` 精确截断导数），激活显存砍 6× |
| `_fused_read_decay_prep` | [`causalKernelMixer.py#L2854`](../models/utils/causalKernelMixer.py#L2854) | 融合读路由去均值 L2 归一 + `sigmoid(td + retention_prior)` + 确定性 `d_prior` 归约 |
| `_fused_value_residual` | [`causalKernelMixer.py#L2915`](../models/utils/causalKernelMixer.py#L2915) | 融合 `sigmoid(vg)` + `ctx + (vf - ctx) * vg` → FP32 `write_val` |
| `_fused_soft_rmsnorm_outgate` | [`causalKernelMixer.py#L3016`](../models/utils/causalKernelMixer.py#L3016) | 融合大 `eps=0.25` Soft-RMSNorm + `sigmoid(og)` 乘出 BF16 喂 `history_proj` |
| `_fused_silu_mul` (`DenseSwiGLU`) | [`denseSwiGLU.py#L87`](../models/utils/denseSwiGLU.py#L87) | 融合 `F.silu(gate) * up` 前反向，34L 再省 ~1.5 GiB 激活显存 |

### 模块三：Batched Muon + 高矩阵转置修正 + Foreach AdamW（[`training/muon.py`](../training/muon.py)）

- **修复 4×–16,384× 隐藏性能大坑**：原 `_newton_schulz` 始终计算 `A = X @ X.t()`（对 `causalconv (512, 4)` 算成 `512×512` 而非 `4×4`，对 `ffn_gate/up (2048, 512)` 算成 `2048×2048` 而非 `512×512`）。利用 $\operatorname{NS}(X^\top) \equiv \operatorname{NS}(X)^\top$，在 `d_out > d_in` 时先转置（同时严格按转置前原始 `(part_out, part_in)` 计算 `scale = max(1.0, (part_out/part_in)**0.5)`）；
- **按形状分桶 `torch.bmm` + `torch._foreach_*`**：将 542 个 2D/分块矩阵归并为少量同构桶批量完成 5 步 NS 正交化（[`_newton_schulz_batched`](../training/muon.py#L53)），AdamW 组同步向量化，100% 保留原有 `state_dict` 键名兼容历史 `training_state.pt`。

---

## 二、A800 80GB 端到端真机前后实测对比

环境：NVIDIA A800 80GB PCIe（`8819`），PyTorch `2.10.0+cu128`，Triton `3.6.0`，`B=32, grad_accum=8 (effective_batch=256), T=1024, recompute=0, bf16_amp`（2 warmup + 3 measured steps）：

| 模型配置 | 版本 | 吞吐（tok/s） | 提速倍数 | 峰值显存 | Muon 单步耗时 | 优化器 Kernel 数 | 预估 0.25B (954 步) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **方案 1（26L / 4C, `147.84M`）** | 优化前 (`6d91fd2`) | `36,851` | `1.00×` | `59.25 GiB` | `402.6 ms` | `26,189` | ~118 min |
| **方案 1（26L / 4C, `147.84M`）** | **优化后 (`5a6801c`)** | **`60,916`** | **`1.65× (+65.3%)`** | **`49.53 GiB (-9.72 GiB)`** | **`131.2 ms (3.07×)`** | **`640 (-97.6%)`** | **~68 min** |
| **方案 2（34L / 8÷3C, `148.66M`）** | 优化前 (`6d91fd2`) | `30,359` | `1.00×` | `68.23 GiB` | `383.3 ms` | `33,929` | ~139 min |
| **方案 2（34L / 8÷3C, `148.66M`）** | **优化后 (`5a6801c`)** | **`52,067`** | **`1.72× (+71.5%)`** | **`56.96 GiB (-11.27 GiB)`** | **`136.0 ms (2.82×)`** | **`720 (-97.9%)`** | **~80 min** |

> **后续极限 Microbatch 扫测补充**：在释放 `9.7–11.3 GiB` 显存后，我们进一步在 A800 80GB 上扫描了无重算极限 `microbatch`（完整数据见 [Exp 07 第五节](exp-07-iris-1c-v4-ablations-and-survey.md#五a800-80gb-max-microbatch-极限吞吐与显存扫描)）：26L 极限 `mb=48`（`61,470 tok/s`, `+0.97%`, `73.3 GiB` alloc；`52` OOM），34L 极限 `mb=44`（`53,261 tok/s`, `+2.19%`, `77.6 GiB` alloc；`48` OOM，安全档 `40` 为 `+1.70%` / `70.8 GiB`）。证实 `mb=32`（`32,768` tok/microbatch）已充分打满 A800 108 SM，是兼顾吞吐与显存余量的最佳默认档位。

---

## 三、Agent 2 全项真机验收铁证（14 项全 PASS）

| # | 验收测试项目 | 结果 | 核心量化铁证 |
| :---: | :--- | :---: | :--- |
| 1 | 全部 6 个融合 Triton 核（前反向、边界、非连续、混合精度、`B=0`） | **PASS** | `dual_conv` fwd `0.0` / bwd `7.63e-6`；`read_decay` bwd `4.02e-7`；`val_res` `2.98e-7`；`soft_rms_og` `3.06e-7`；`silu_mul` `1.43e-6` |
| 2 | 3L `IrisForCausalLM` Prefill + `T=1` 逐 token 推理 vs 并行（RBW & RAW） | **PASS** | `max_logit_err = 1.40e-09` |
| 3 | `multi_slot_scan` 全维度/边界扫测（`M,D ∈ {2..128}`, `T ∈ {1..1024}`） | **PASS** | `ieee` fwd `< 5e-5` / bwd `< 2e-4`；`tf32` 真实先验分布下所有梯度相对误差 `1.33e-3 ~ 1.52e-3` |
| 4 | Batched Muon vs 串行 Muon + 老 `checkpoint-954/training_state.pt` 加载 | **PASS** | CUDA `max_diff = 2.98e-08`，CPU `2.38e-07`，`state_dict` 键 100% 一致，真实老点加载更新通过 |
| 5 | 历史旧配置兼容（`num_slots=1`, `1C-v2`, `retention_prior=None`）+ `recompute` | **PASS** | 全部有限无误；`enable_recompute()` vs 非重算在 FP32 与 BF16 AMP 下均 **`0.00e+00` 位级一致** |
| 6 | **真实 `evaluate.py` 全量 WikiText-2**（Plan 2 `checkpoint-954`, 62 篇 / 297 窗口） | **PASS** | **`word_ppl = 105.16205704`** vs 基准 `105.16205134`（**差值 `5.69e-06`**） |
| 7 | **真实 `train.py` 4 步连续 vs 2+2 续训**（Plan 2 34L, BF16 AMP） | **PASS** | `loss`, `raw_grad_norm`, `max_abs_grad`、全部参数（SHA256 `c227d31927227f1d...`）及 852 优化器张量 **`0.0` 位级一致** |
| 8 | **真实老 `checkpoint-800` 跨代码续训**（`--allow-code-change`, 第 801–802 步） | **PASS** | Step 801 `loss=3.827547` vs 原 `3.827551`（差 `3.81e-6`），Step 802 `3.775419` vs `3.775383`；实时吞吐 **`29,872 → 51,180 tok/s (+71.3%)`**，峰值显存 **`68.80 → 57.52 GiB (-11.28 GiB)`** |

高速 A800 引擎就位后，12L 消融实验吞吐直接冲上 **`~105,000 tok/s`**（单组 21M token 仅需 ~3.5 分钟），为 **[Exp 07: Iris-1C-v4 纯原生消融与 12 篇架构调研](exp-07-iris-1c-v4-ablations-and-survey.md)** 提供了高效验证平台。
