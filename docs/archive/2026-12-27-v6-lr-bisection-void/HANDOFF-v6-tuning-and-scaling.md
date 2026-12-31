# 交接文档:Iris-1C-v6 超参调优与 1B/3B tokens 放大

> 原交接基于 `9530a38`，接手时仓库为 `ff72ba7`。当前固定 Iris-1C-v6 定稿版模型、优化器分组及裁剪策略，二分搜索峰值学习率，再逐步扩大训练 **token 数**。本轮没有修改训练引擎或模型。详见 [Exp 10](exp-10-iris-1c-v6-025b.md) 与 [Exp 11](exp-11-v6-tuning-and-scaling.md)。

## 从这里继续（2026-12-27 18:31，北京时间）

**在跑 34 层 954 步确认：`lr34_3875`（8818，0.003875）与 `lr34_400`（8819，0.004）。** 12 层扫描已到停止宽度 `[0.00375, 0.004]`；边界 `0.004` 实测 Slim PPL **96.065**，仍低于 `0.003875` 的 97.584，但多轴分化（`IntIdx(acc_norm)` 2.206 对 2.677、合成覆写 57.8 对 65.6、8 桶 7/8、Slim 窗胜 1,575/2,000）。用户指出短筛噪声大、偏向大 LR 且大 LR 可能在大预算过早收敛，故不自动外扩 12 层区间，改由 34 层实测决定；两条 34L 臂与定稿基线 `v6-init965`（峰值 0.002）对比。1B / 3B 尚未启动。8819 的 1B / 3B 数据已补齐并核验完成。

| 已完成运行 | 峰值 LR | Slim 全量 PPL ↓ | Wiki 词 PPL ↓ | LAMBADA 准确率 | IntIdx norm / acc | Needle d≈2020 | 裁剪步数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| lr15 | 0.0015 | 195.288 | 670.781 | 0.00% | 0.448 / 2.067 | 21.9% | 3 |
| lr20、ctrl1a、ctrl2 | 0.002 | 153.379 | 510.457 | 0.02% | 0.895 / 2.128 | 12.5% | 2 |
| lr225 | 0.00225 | 138.929 | 453.745 | 0.06% | 1.835 / 2.566 | 15.6% | 2 |
| lr25a | 0.0025 | 127.207 | 408.873 | 0.21% | 2.129 / 2.102 | 15.6% | 2 |
| lr275 | 0.00275 | 119.397 | 378.717 | 0.37% | 2.037 / 2.074 | 9.4% | 2 |
| lr30 | 0.003 | 112.568 | 354.569 | 0.49% | 2.732 / 1.857 | 12.5% | 2 |
| lr325 | 0.00325 | 108.199 | 338.555 | 0.70% | 2.331 / 2.159 | 12.5% | 3 |
| lr35 | 0.0035 | 103.345 | 319.664 | 0.97% | 2.729 / 2.535 | 3.1% | 2 |
| lr375 | 0.00375 | 99.269 | 305.706 | 1.34% | 2.943 / 2.168 | 9.4% | 4 |
| lr3625 | 0.003625 | 100.677 | 309.847 | 1.16% | 2.465 / 2.378 | 12.5% | 2 |
| lr3875 | 0.003875 | 97.584 | 298.478 | 1.57% | 2.677 / 2.207 | 12.5% | 3 |
| **lr40** | **0.004** | **96.065** | **294.315** | **1.57%** | 2.206 / 2.236 | 9.4% | 3 |

- **进展**　12 层区间轨迹 `[0.001, 0.003] → [0.002, 0.003] → [0.0025, 0.003] → 扩展 [0.002, 0.004] → [0.003, 0.004] → [0.0035, 0.004] → [0.00375, 0.004]`，边界 0.004 仍使 Slim 下降；所有 12L 对照均为 220/220 步、阈值复算差异为 0、四项常识 BF16；`ctrl2` 复现 `lr20` 全部指标。34 层对照基线 `v6-init965`：Slim 36.347、Wiki 92.191、LAMBADA 14.22% / 512.52、IntIdx 6.917 / 5.243、Needle 18.8%、裁剪 31 步。
- **接手先查**　8818 `lr34_3875.run.log` 与 8819 `lr34_400.run.log` 均应运行约 954 步、预计训练 70–75 分钟（约 19:30–19:40 完成训练，随后自动评测）。检查日志、`nvidia-smi`，避免重复启动。
- **后续决策**　34L 完成后分别与 `v6-init965` 比较完整多轴（Wiki、Slim、LAMBADA、覆写、4K、8 桶、寻针、IntIdx）以及裁剪次数、梯度峰值、训练曲线；若 0.003875 / 0.004 在 34L 都不优于定稿，或只在短筛占优，则回测更低的 34L 候选（如 0.003 / 0.0035），并据实记录“短筛高 LR 未迁移”；若候选在 34L 确实改善且无系统性回落，再进入 1B A/B（一臂候选、一臂同预算 `v6-init965` 0.002 控制，3815 步）。**裁剪、预热 25、WD、结构不变。**
- **数据**　8818 与 8819 的 1B / 3B 数据均已核验：8819 已补齐全部 2,930 片（LAN 直传 2,138 片），`data-1b/verified.json` 的 3,815 步摘要（`prefix_manifest=f7d90070…`、`row_digest=48da4e66…`）与 8818 一致，`data-3b/verified.json` 的 11,444 步摘要（`prefix_manifest=5347fcd5…`、`row_digest=581036f1…`）也已生成；两端 `unique_inputs` 与 `data_manifest` 相同。两机过滤后的重写分片文件字节摘要不同（pyarrow 版本差异），逐行摘要一致。详见 [Exp 11](exp-11-v6-tuning-and-scaling.md)、[实测 CSV](exp-11-v6-metrics.csv)、[数据清单](exp-11-v6-data.json)。

### 新会话快速检查（只读）

在本地工作区执行以下命令。若进程结束却没有 `EVALUATED`，先查看日志末尾和已有产物，避免从头重训。下列检查针对当前试验，后续试验替换相应目录名。

```bash
ssh 8818 'cd /home/sl/iris-v2/runs/v6-tune-20261227 && /home/sl/miniconda3/envs/mamba/bin/python monitor.py lr34_3875 && tail -c 500 lr34_3875.run.log'
ssh 8819 'cd /home/sl/iris-v2/runs/v6-tune-20261227 && /home/sl/miniconda3/envs/lerobot/bin/python monitor.py lr34_400 && tail -c 500 lr34_400.run.log'
```

本地 `runs/v6-tune-20261227/` 的 `bash collect.sh 8818 lr34_3875`、`bash collect.sh 8819 lr34_400` 仅收集日志和指标；`python3 multi_axis.py lr40:lr3875` 可复核多轴配对。评测完整后依次运行 `python3 report.py`、`python3 sync_docs.py`、`python3 verify_docs.py`。二分方向、当前状态和后续安排需同时写回本节。脚本和原始试验目录在 Git 忽略的 `runs/`，切换工作区时一并保留。

## 接手记录（北京时间，2026-12-27）

- **16:53**　从 `ff72ba7` 接手。本地、8818、8819 的训练、模型和评测入口 SHA-256 一致。两端 245 个训练分片（每片 1,000 行）、Wiki 62 篇原文、Slim、LAMBADA 与分词器均已核对。独立单卡启动 `runs/v6-tune-20261227/lr20`（8818，峰值 0.002）和 `lr25`（8819，0.0025）。均固定 12 层、69,257,308 参数、220 步、预热 25 步、`x_init=0.965`、种子 2027，筛选时只变峰值。历史 12 层结构消融的初值和预热不同，不作本轮对照。
- **16:54**　复查官方 `iris-1c-v6-planA-init965-34l-025b-seed2027/rank0.jsonl`，第 19 步原始梯度范数 17.808，阈值 5.0。确认 `h_out_rms` 来自两机 `runs/v6_deep_mri.py` 的离线逐层探针。8818 大目录前 245 片缺 12 片，其余 233 片逐字节相同。正从原始 SlimPajama 数据目录核验连续前 2,930 片，不混入 `train-*` 别名。
- **16:59**　已核对定稿版 `run.json`、`rank0.jsonl` 与训练代码。官方 954 步逐步复算 EMA 和裁剪阈值，差异 0。两台机器 `training/engine.py` 的 SHA-256 与定稿版相同（`19df701d6d88e4d225523958f53579dcb5232950f315dd8621fd321eb4bd01ea`）。两端训练集 245,000 个 1,024-token 输入均未检出完全重复或与 Wiki、Slim 评测输入整窗相同的行。已核原始前 2,930 片的文件哈希，正在补片。
- **17:01**　两组均完成 220 步，`lr20 / lr25` 的 Slim 全量验证 PPL 为 153.379 / 127.002，Wiki 为 510.457 / 409.081。尚缺左半区数据，暂不收缩。已从 Exp 10 和服务器日志补齐词嵌入锚点及撤掉 S3b 的反例，见 (d)。
- **17:05**　发现 8819 的历史 `v6-init100` 和本轮 `lr25` 导出时，命令指定 BF16，但 `lm_eval` 结果的 `config.model_dtype` 为 `torch.float32`。8818 定稿 `v6-init965` 及 `lr20` 均为 `torch.bfloat16`。在 8819 复现 Transformers 5.5.4 将 dtype 留在 `config.dtype`、未转交给导出包装器。隔离的导出副本回读该字段后，已逐张量比对 495 项状态与原 FP32 检查点直接转 BF16 的结果，全部相同。弃用本轮误用 FP32 的四项常识分数，待复评。独立 FP32 的 Wiki、Slim、LAMBADA 和训练裁剪策略不受此问题影响。
- **17:11**　12L 左中点 `0.0015` 得到 Slim 195.288、Wiki 670.781，中心跨机复跑为 153.004 / 508.995。三个点初步指向右半区 `[0.002, 0.003]`，两个新中点将为 `0.00225 / 0.00275`。因 8819 原环境存在数值差异，安排在 8818 重测右中点、在对齐 PyTorch 2.9.1 / Triton 3.5.1 / Transformers 5.20.2 的 8819 重测中心。8818 的 1B 数据已通过过滤后全量核验，详见 c.3。
- **17:17**　对齐 8819 的项目内运行环境后，`ctrl1a` 前 122 步与 8818 的 `lr20` 在 loss、梯度范数、EMA 推导的阈值、LR 和输入摘要上逐步吻合。未更改任何系统环境。已补齐并核对所有 144 片源文件。另核过原始输入内任意位置的连续 50-token 重合，原始探点排除重合窗后选优方向未变。
- **17:20**　**跨机复现通过**。对齐运行环境后的 `ctrl1a`（8819）与 `lr20`（8818）在 220/220 步的损失、梯度范数、裁剪阈值、学习率和输入哈希完全一致。逐参数名排序，将名称、零字节、张量原始字节更新至 SHA-256，末步 495 项状态均得到 `ab2cb34d437242e7df331b95be925a95b205c1fe69672fd87887ba4fd61194d0`。此前 `ctrl1`、`lr25` 留作环境核查，不用于选择区间。3B 原始 2,930 片找到 97 条重复，均为 1,025 个 token 全相同，正复核独立去重副本。
- **17:21**　第一轮二分实测（全部取 8818 同环境）`0.0015 / 0.002 / 0.0025` 的 Slim PPL 分别为 195.288 / 153.379 / 127.207。右中点相对中心改善 17.06%，2,000 窗均胜，剔除 35 个重合窗后仍为 130.254 对 157.038。保留 `[0.002, 0.003]`，下一轮取 `0.00225 / 0.00275`。8818 已完成 3B 去重核验。
- **17:24**　首轮全评测核验通过，`ctrl1a` 在对齐环境中也已确认 BF16。当前运行 `lr225`（8818）和 `lr275`（8819）。3B 部分文本重合结果已补入 c.3。
- **17:31**　第二轮 `0.00225 / 0.0025 / 0.00275` 的 Slim PPL 依次为 138.929 / 127.207 / 119.397，保留 `[0.0025, 0.003]`。右中点相对本轮中心赢 1,988 / 2,000 个 Slim 窗与 62 / 62 篇 Wiki。两轮连续向右，下一组复跑定稿中心并测原上界 `0.003`。若上界仍改善，按预设向外扩 0.001，以 `0.003` 为中心重设 `[0.002, 0.004]` 并复用已测点。若未改善，回到保留区间测 `0.002625 / 0.002875`。
- **17:46**　`lr30`（8818）与 `ctrl2`（8819，对齐环境）完成评测并收回本地核验。`lr30` 的 Slim PPL 112.568、Wiki 354.569、LAMBADA 0.49% / 18377.13、IntIdx 2.732 / 1.857、Needle 12.5%，四项常识为 BF16；相比 `lr275` 的 Slim 下降 5.72%，1,991 / 2,000 窗改善，判定原上界仍在改善，扩展区间至 `[0.002, 0.004]`。`ctrl2` 与 `lr20` 逐步损失、输入、梯度与裁剪摘要一致，全部指标相同，复现通过。`lr30` 的 IntIdx 较 `0.00275` 回升但 `acc` 口径下降，Needle 由 9.4% 回到 12.5%，单点波动留待 34 层复核。
- **17:46**　34 层定稿 26 步续跑门禁通过：`gate26` 与官方定稿前 26 步全部字段一致，`gate26r` 从 `checkpoint-24` 恢复后与不中断轨迹逐步一致，末步 1,397 项模型状态逐项相同。8818 随即启动 `lr35`（峰值 `0.0035`，12 层 220 步）用于扩展区间 `[0.002, 0.004]` 的右中点。8819 仍在运行旧环境 `lr25 / ctrl1` 的 BF16 常识复评，结果只作历史记录，不参与本轮选择。
- **17:53**　按用户要求，参照 Exp 10 架构迭代的多轴评价方式，对已完成的相邻 LR 点逐项配对复核（`runs/v6-tune-20261227/multi_axis.py`）：Wiki 全文 8 个互斥桶每步均 8/8 改善，配对 Wiki 篇胜 61–62/62、Slim 窗胜 1,988–2,000/2,000、LAMBADA 篇胜 3,213–3,649/5,153，真实覆写与 4K 外推同向改善，与 Slim 方向一致；`lr30` 的合成覆写（57.8 对 64.1）与 `IntIdx(acc)`（1.857 对 2.074）回落单独标注，待 34 层复查。已把多轴复核写入 Exp 11 与本文件当前规则。8819 `lr25 / ctrl1` 的 BF16 常识复评已完成并收回，标记 `primary=0`，只存档。
- **17:57**　`lr35`（0.0035，8818）完成全部评测并核验：Slim 103.345、Wiki 319.664、LAMBADA 0.97% / 13460.16、IntIdx 2.729 / 2.535、Needle d≈2020 3.1%、裁剪 2 次。相比 `lr30` 的 Slim 112.568 降 8.19%，Slim 窗 1,992/2,000、Wiki 62/62、LAMBADA 31 对 25 篇正确、8 桶 8/8、合成覆写 60.9 对 57.8、4K 5.4360 对 5.5591 均改善；保留 `[0.003, 0.004]`。随即在 8819 启动 `lr325`（0.00325）、在 8818 启动 `lr375`（0.00375），两卡并行、对齐环境。
- **18:09**　`lr325`（0.00325，8819）与 `lr375`（0.00375，8818）完成并核验：Slim 108.199 / 99.269、Wiki 338.555 / 305.706、LAMBADA 0.70% / 1.34%、IntIdx 2.331/2.159 与 2.943/2.168、裁剪 3 / 4 次、梯度峰值 4.606 / 5.450。第 4 轮右中点最低，**当前最佳区间 `[0.0035, 0.004]`，已测最优点 `0.00375`**。多轴复核 `lr375` 对 `lr35` 8 桶 8/8、Slim 1,933/2,000、Wiki 62/62、真实覆写与 4K 改善，合成覆写与 IntIdx(acc) 回落，已记入 Exp 11。18:10 启动第 5 轮 `lr3625`（8819）与 `lr3875`（8818）。
- **18:09**　8819 的 1B / 3B 数据补齐并核验完成：从 8818 经局域网直传缺失的 2,138 片（修正 1 个断点残片），`prepare.py` 用与 8818 相同的源顺序和去重记录生成 `data-1b`、`data-3b` 与 `verified.json`。两端 3,815 与 11,444 步的 `prefix_manifest`、`row_digest`、`cursor`、`unique_inputs` 和 `data_manifest` 全部一致；仅过滤重写分片的文件字节摘要因 pyarrow 版本不同而异。8819 现在具备 1B / 3B 启动条件。
- **18:22**　第 5 轮 `lr3625`（8819）与 `lr3875`（8818）完成核验：Slim 100.677 / 97.584、Wiki 309.847 / 298.478、LAMBADA 1.16% / 1.57%、裁剪 2 / 3 次。右中点最低，`[0.00375, 0.004]` 宽度 0.00025 达到规则停止宽度；`lr3875` 为已测最优点，但相对 `lr375` 的 Slim 胜率降到 1,621 / 2,000、8 桶 7/8、短中距寻针 0/5，增益一致性与幅度变弱。`0.004` 此前从未实测，按用户疑问在 8819 启动 `lr40`（0.004）核验边界。用户指出 12 层短筛噪声大、可能偏向大 LR，大 LR 在更大预算可能过早收敛；据此不再自动外扩 12 层区间，改由 34 层与同预算对照决定。18:23 在 8818 启动 `lr34_3875`（34 层、954 步、峰值 0.003875）确认 12 层最优能否外推到 0.25B token。
- **18:31**　`lr40`（0.004，8819）完成并核验：Slim 96.065、Wiki 294.315、LAMBADA 1.57% / 9711.61、IntIdx 2.206 / 2.236、裁剪 3 次、梯度峰值 4.563。Slim 仍低于 `lr3875` 的 97.584（Slim 窗 1,575/2,000、Wiki 55/62），但 `IntIdx(acc_norm)` 2.206 对 2.677、合成覆写 57.8 对 65.6、8 桶 7/8、4K 远距召回 5.4003 对 5.3834 略差，短筛多轴开始分化；按调整规则不自动继续外扩 12 层。18:32 在 8819 启动 `lr34_400`（34 层、954 步、峰值 0.004），与 `lr34_3875` 两卡并行，对照 `v6-init965`（0.002）。`lr34_3875` 前 36 步观察：第 10 步损失 8.5710（定稿第 10 步 9.3658），预热 25 步内裁剪 17 次、最大梯度 12.129（定稿同段裁剪 19 次、峰值 17.808），早期未见更严重尖峰。

## 当前执行规则（优先于下方原计划）

**只搜索峰值学习率，固定定稿版裁剪策略。** 第一步 EMA 等于原始梯度范数，随后先更新 `ema = 0.9 * ema + 0.1 * norm`。按日志的 1 起始步号，第 1–25 步阈值为 5.0，第 26 步起为 `min(5, max(1, 2 * ema))`。固定预热 25 步，梯度不同可使各组后续阈值不同。每组逐步复算。其他超参、模型及数据协议不动。

**峰值 LR 区间二分。** 在看到首轮验证集结果前登记，中心取定稿值 `c=0.002`，先以其一半为半宽，区间 `[0.001, 0.003]`。按两半各自的中点 `0.0015 / 0.0025` 与中心比较。先前单独启动的 0.0025 为探索点，本轮补左点并复跑中心。以 Slim 2,000 窗未舍入平均 NLL（等价于 PPL）最小为准，同分取更接近定稿值者。**每个新点同时按 Exp 10 架构迭代的多轴口径复核**（Wiki 全文与 8 个互斥桶、Slim 配对窗、LAMBADA 配对篇、真实/合成覆写、4K 外推与远距召回、8-Key 寻针、常识四项与 IntIdx 双口径），不只看单一 Slim 指标；出现系统性能力回落时单独标注，不盲目把 Slim 最优晋级 34 层。若左、右中点最好，分别保留左半、右半；中心最好则保留两中点之间。继续取新半区中点，直至区间宽度 ≤0.00025。若连续向原边界收缩，先核验边界，仍改善则向外按当前初始半宽扩一档重新夹逼，不以边界冒充内部最优（本项已按用户 18:20 指示调整：12 层短筛噪声大且偏向大 LR，边界 `0.004` 仍照常实测，但即使继续改善也不再自动向外扩张 12 层区间，改由 34 层 / 更大预算同预算对照判断）。该方法依赖局部单谷假设，只报告已测最优。每轮保留同日程定稿对照。12L 只筛选，34L 必须单独确认。[实测表、区间轨迹与多轴复核](exp-11-v6-tuning-and-scaling.md)。

### 复跑与核查

- 两机实验根目录均为 `/home/sl/iris-v2/runs/v6-tune-20261227`，所有新运行使用独立目录。8818 使用 `bash trial.sh run <新名称> 220 <峰值>`，8819 使用 `bash official.sh run <新名称> 220 <峰值>`。名称用小写字母开头，只含小写字母、数字和下划线。`220 / 954 / 3815 / 11444` 对应 12L 短筛与三档 34L 训练，脚本按预算选择数据目录。运行前确认 GPU 空闲，不覆盖现有结果。
- 8818 沿用原 `mamba`，8819 在原 `lerobot` 进程内设置 `PYTHONPATH="$B/hf-runtime:$B/runtime"`（`B` 为上述根目录）。两机均为 PyTorch 2.9.1+cu128、Triton 3.5.1、Transformers 5.20.2、lm_eval 0.4.13。不要用未对齐的 8819 原环境复跑。训练使用原 `train.py`，评测走原 `evaluate.py`、`runs/v6_deep_mri.py` 和 `runs/export_hf_for_lmeval.py`。以 `config.model_dtype` 确认四项任务实际为 BF16。
- 本地同名 `runs/` 目录（Git 忽略）保存去重清单、各臂日志和评测快照。`python3 report.py` 从日志复核日程、裁剪、数据摘要及评测分母，`python3 intervals.py 0.001 0.003 lr15 lr20 lr25a` 可复算首轮。版本库内 [CSV](exp-11-v6-metrics.csv) 给出数值及摘要，`primary=0` 的旧环境探索数据不参与决策。12L 不使用仅适用于 34L 的 MRI 第 23–33 层汇总字段。

## (a) 现状与官方复现命令

官方模型 `v6-init965`(Gen 7,34L,`149,171,802` 参数,严格 `1x LR`),详见 Exp 10。

服务器脚本 `/home/sl/iris-v2/runs/launch_1c_v6_planA_34l.sh`（已于 8818 读取全文，仓库内无此脚本）。运行时使用该机原 `data-025b` 的数据根目录作为 `DATA`，`OUT` 必须是未使用过的新路径。训练段完整参数如下。

```
python -u train.py --data "$DATA" --output "$OUT" --steps 954 --warmup-steps 25 \
  --effective-batch 256 --microbatch 32 --seq-len 1024 --seed 2027 --save-every 200 --keep-checkpoints 2 --workers 2 \
  --n-layer 34 --hidden-size 512 --num-heads 8 --expansion 1 --num-slots 64 --intermediate-size 1344 \
  --ffn-taper-ratio 0.6 --retention-prior-mode head_stratified --slot-erase --readout-mode read_before_write \
  --gate-granularity head --state-norm-eps 0.25 --decay-lora-rank 64 --out-gate-rank 96 --value-gate-rank 64 \
  --bandsplit-conv --kernel-slot-bias --h47-sparse-coupled-erase --short-dc-scan --state-aware-out-gate \
  --use-decoupled-residual-stream --residual-x-init 0.965 --use-content-aware-write-erase
```

随后脚本依次跑 `evaluate.py`(WikiText-2 FP32 bs4、Slim bs4、LAMBADA bs32)与 `export_hf_for_lmeval.py` + `lm_eval`(hellaswag,arc_easy,arc_challenge,piqa;0-shot;bf16;bs32)。核对:该脚本的 flags 与 Exp 10 所述 v6-init965 配置(34L、d512、H8、M64、inter1344、taper0.6、x_init0.965、S3b、严格 1x LR)一致;用这些 flags 在 meta device 构造 `IrisConfig`+`IrisForCausalLM` 实测 `count_params` = **149,171,802**(= Exp 10 的 149.17M ✓)。

`train.py` 默认值(已核实):`--steps 954`、`--warmup-steps 25`(L51)、`--effective-batch 256`、`--seq-len 1024`、`--seed 2027`、`--peak-lr 0.002`、`--min-lr-ratio 0.03`、`--weight-decay 0.1`、`--hidden-lr-multiplier 2.0`、`--num-slots 64`、`--local-kernel-size 4`、`--out-gate-rank 96`、`--value-gate-rank 64`、`--decay-lora-rank 64`、`--residual-x-init 1.0`;`--microbatch` 必填。`train.py` L462-463 关闭 TF32。

### 基线表(0.25B,全部取自 Exp 10)

| 模型 | Wiki2 word_ppl | Slim Val | LAMBADA acc/PPL | HS | ARC-E | ARC-C | PIQA | IntIdx(acc_norm) |
|---|---|---|---|---|---|---|---|---|
| **v6-init965(官方)** | **92.19** | **36.35** | 14.22% / 512.52 | 26.77 | 32.49 | 21.76 | 57.78 | **6.92** |
| v6-init100 | 93.09 | 36.62 | 14.73% / 499.42 | 27.17 | 32.20 | 21.84 | 56.75 | 6.36 |
| v5 Plan A | 96.39 | 37.81 | 14.46% / 513.68 | 27.08 | 32.62 | 22.44 | 56.20 | 6.18 |
| RWKV-7 native | 115.06 | —(Exp 10 亦无) | 10.44% / 772.73 | 26.73 | 32.37 | 21.33 | 56.53 | 5.94 |

**历史口径说明。** 已逐个读取 12 份原始 `lm_eval` 结果。8818 的 6 个模型含 `v6-init965` 均为 BF16，8819 的 Iris-1C、Iris-1C-v2、v3 P2、v4 P2、v5 Plan B、`v6-init100` 的四项常识任务均记录为 FP32。保留历史记录，不作本轮同精度比较。`v6-init965` 的历史定稿成绩已从原始 JSON 复算。

数值取自 Exp 10 L212-227 总表,并与 `lmeval_history_12models.json` 的 `acc_norm` 逐项对齐(12 模型全部吻合;IntIdx 复算亦吻合)。唯一的"—"(RWKV-7 native 的 Slim Val)在 Exp 10 总表中本身即为 "—",无数据。用 HS/E/C/P 复算 v6-init965:(4·26.77+2·32.49+2·21.76+6·57.78−500)/9 = 6.918 ✓。未归一化 `IntIdx(acc)` 为 5.24(ARC-C acc 16.38% vs acc_norm 21.76%),故主口径用 acc_norm。

## (b) 超参调优计划

**现状(已核实,`training/core.py`、`training/engine.py`):**
- 优化器 `CountedMuon`(Muon + AdamW),`make_optimizer` 在 core.py L34。momentum 0.95、nesterov、ns_steps 5 为 `Muon` 默认(`training/muon.py` L93-95);实际取值由 `p["optimizer"]` 传入。
- param groups(core.py):`hidden_muon`(lr_scale=`hidden_lr_multiplier`=2,wd,`muon_chunks=1`)、`gate_muon`(同 lr_scale,`muon_chunks=gate_chunks`,`decay_lora_rank>0` 时 2 否则 3,L43)、`local_muon`(lr_scale 1,wd)、`adamw`(lr_scale 1,**wd=0**)。embedding / lm_head、retention_prior 及 v5/v6 标量(`r_bias, w_bias, replenish_scale_h47, state_gate_w, state_energy_proj.weight, res_xm/xf/ffn/hist/out_scale`)走 Adam 路径、严格 1x LR、wd 0(具体归组请读 core.py L43-100)。`optimizer_groups_cover_all` 检查:每参数恰在一组。
- 调度 `lr_at`:线性 warmup `low+(peak-low)(step+1)/warmup`,随后余弦至 `peak*min_lr_ratio`。peak 0.002、min_lr_ratio 0.03、warmup 25、wd 0.1。
- 梯度裁剪(engine.py L99-101):`ema=0.9*ema+0.1*norm`;`clip = 5.0`(step<warmup),否则 `min(5, max(1, 2*ema))`。**实测**：官方 34L 的前 25 步阈值均为 5.0，其中 19 步触发裁剪，全程 954 步共 31 步触发。
- v6 **严格 1x LR 从未调过**(`S2_18` 仅在 12L 上探过标量 15x)。官方 `v6-init965` 第 10、19、20 步梯度范数依次为 9.895、17.808、10.193，第 150 步为 0.371。

**token 放大提示**:(b) 的筛选在 0.25B 上进行,结论需按 (c.5) 分阶段外推到 1B/3B tokens,最优 LR/WD 可能漂移。

**原调参顺序（当前仅执行峰值 LR）**(一次只改一个因素):peak LR → warmup → min_lr_ratio → weight_decay → 分组 LR 倍率(hidden_lr_multiplier 等) → 标量组 LR → 动量 / NS 步数 → batch。

**流程:**
1. 先用 12L 短筛(220 步)。**纠正**:"57.7M"是 **tokens**(220×256×1024≈57.7M,Exp 10 L76/78 写作 `12L / 57.7M tokens`),不是参数量。12L(d512,H8,M64,inter1344)参数量经 meta device 实测 = **69,257,308 ≈ 69.26M**(与 Exp 10 一致;`ffn_taper_ratio` 取 1/3、0.5、0.6 均为等参,同为 69,257,308)。
2. 有希望者再上 34L / 0.25B(954 步)确认。
3. **控制组**:每轮重跑 `v6-init965` 同 seed/数据/日程。
4. 评判:6 数据集 + Slim + OpenSLM + Deep MRI;**ARC-E 与 ARC-C 分列**,不合并。
5. 调参中不混入结构变更。

## (c) token 预算放大到 1B / 3B tokens

> **澄清**:此处"1B/3B"指**训练 token 量**,模型保持 v6-init965(34L,`149,171,802` 参数)不变,**不放大参数**。参数放大的旧调研已压缩到文末"附录:参数放大(非当前目标)"。

### c.1 步数与数据量换算(已核算)

`effective_batch 256 × seq_len 1024 = 262,144 tok/step`;每行样本 = 1 个 1024 token 窗口(shard 中 `input_ids` 长 1025,含 label 位),故 **行数 = steps × 256**。

| 目标 | steps(= tokens / 262,144) | 实际 tokens | 所需 shard 行数(steps×256) | token/param(÷149.17M) |
|---|---|---|---|---|
| 0.25B(现状) | 954 | 250.1M | 244,224(现有 245,000 行) | ≈1.7 |
| 1B | ≈3815(3814.7) | 1,000,079,360 | ≈976,640(≈97.7 万) | ≈6.7 |
| 3B | ≈11444(11444.1) | 2,999,975,936 | ≈2,929,664(≈293 万) | ≈20.1 |

`RankBatchSampler`(training/core.py L162-175)要求 `total ≥ steps*global_batch`,否则断言失败;逐步取 `range(step*256 + rank*local, …)`,即严格顺序、无 shuffle、不回绕。

### c.2 吞吐与时长(**估算**,非实测)

依据:v6 0.25B 单卡实测 57.9–60.4k tok/s、峰值 46.4 GiB(Exp 10)。线性外推(假设 tok/s 不随训练长度变化、不含 eval/保存开销):

- 1B:1e9/60.4k ≈ 16,556 s ≈ **4.6 h**;/57.9k ≈ 17,271 s ≈ **4.8 h**。
- 3B:≈ **13.8–14.4 h**。
- 显存与 0.25B 相同(模型/批不变),约 46.4 GiB,无需 recompute。

**两卡用法**:A800×2(8818、8819)**不是 DDP**,而是 A/B 两臂并行,各跑一个配置(例如 1B 阶段 A=基线、B=调参候选),互不通信。严禁触碰 gpu02。

### c.3 数据核验（2026-12-27）

[下载数据核验清单](exp-11-v6-data.json)。其中 `zero_based_source_pairs_first_removed` 每项为原数据的首次出现行号与剔除行号，均从零计数。`overlap_50_tokens_zero_based` 按验证集原始顺序记录命中过连续 50 个相同 token 的样本下标，Wiki 按 `doc_id` 排序。`row_digest` 使用各行前 1,024 个 token 的小端 uint16 字节逐行计算 SHA-256，再按顺序拼接二进制摘要计算 SHA-256。

- 原始目录来自 Slim 验证集 `manifest.json` 所记录的同源数据根目录。前 2,930 个 `part-%06d.parquet` 按编号生成 `source.sha256`，各文件摘要互异。清单本身 SHA-256 为 `34d2efa4fe15dd0cfb7ef82d33f9988073577ba33f744b2dc0fdb797c8448839`。两机原有训练集前 245 片均与原始文件逐片匹配。每片 1,000 行，原始每行 1,025 个 token，训练只使用前 1,024 个，模型内移位后每行监督 1,023 个位置。
- 8818 的 `/home/sl/SlimPajama-10B/train` 有 31,271 个普通 `part-*` 文件和 925 个 `train-*` 符号链接（含 43 个失效链接），非隐藏项共 32,196。递归普通文件计数还包括隐藏锁、未完成传输和根目录杂项，不能用来计算训练行数。前 2,930 片缺 156 片，前 245 片缺 12 片。现存 2,774 片全部与源文件摘要一致。
- **只使用连续、同名、单份的分片。** 先用原 `data-025b` 的 245 片，其后复用核验通过的 2,541 片，另从原始目录补 144 片。8819 已核实空间足够，独立准备同一前缀。完整性、行长、范围、输入重复及评测整窗交集通过后，才在 `runs/v6-tune-20261227/` 下建立 `data-1b/train` 和 `data-3b/train`。不改原目录，不使用 `train-*` 别名或回绕。
- **证据范围。** 原训练集 245,000 行的前 1,024 个 token 按小端 uint16 编码逐行 SHA-256 去重，0 重复。与协议构建出的 Slim 2,000 窗及 Wiki 297 窗完全相同行数均为 0。整窗比对不能排除部分文本、跨窗或语义重合。
- `training/data.py` 的 `manifest_prefix_hash` 只覆盖相对路径和已消费行数，文件内容由前述独立 SHA-256 校验。原 954 步清单前缀为 `8be0853792c27c1c14f620623624e2a006480211a6db330ab57900943fb4ca87`。

**1B 实测（8818）**　前 977 片共 977,000 行，`part-000880` 中 9 行与更早行的全部 1,025 个 token 相同。保留首次出现的行，在新目录仅重写该片，剔除片内从 0 开始计数的行号 323、324、333、334、338、339、349、350、356。剩余 976,991 行按源顺序排列。再次读取全部分片验证训练输入无完全重复、与两套评测输入整窗相同数为 0，原 244,224 行的内容与清单前缀不变。3,815 步消费 976,640 行，下一游标为第 976 片第 649 行。训练用 `prefix_manifest=f7d90070e81af2a61639b032c8c0858adc2e484c3e4a1f6d679f280893ae9303`。原始分片未改动，过滤记录和哈希见 `data-1b/verified.json`。

**3B 实测（8818）**　原始 2,930 片内有 97 行重复，均为整行 1,025 个 token 完全相同，分布在 15 个分片。按与 1B 相同的规则过滤后，可用 2,929,903 行，输入重复和 Wiki/Slim 评测输入整窗相同均为 0。原 0.25B 和 1B 的行级 SHA-256 与清单前缀逐一复核相同。11,444 步消费 2,929,664 行，下一游标为第 2,929 片第 761 行。训练用 `prefix_manifest=5347fcd58df8959f4aa1c754b0956491389ca52a758c7b1a6b73d803d0c9403e`。清单见 `data-3b/verified.json`。

**8819 复核（2026-12-27 18:09）**　8819 已补齐全部 2,930 片：245 片原有、508 片先前接收、2,138 片经两机局域网直传，逐片 SHA-256 与 `source.sha256` 一致。用同一 `prepare.py` 和 `audit-977.json / audit-2930.json` 在 8819 生成 `data-1b / data-3b`。两端 220、954、3,815、11,444 步的 `prefix_manifest`、`row_digest`、`cursor` 及 `unique_inputs = 976,991 / 2,929,903`、`data_manifest` 完全一致；逐行内容相同，因此在 8818 做的重复、评测整窗交集与重合窗口检查同样成立。`data-*/sha256.txt` 与 `bytes_manifest` 不同，仅涉及过滤后重写的分片文件字节（8819 的 pyarrow 版本不同），不影响行摘要或训练输入。

**部分重合检查**　另对每个训练窗口内任意位置的连续 ≥50 个 token 作精确比对。候选由滚动哈希定位，命中再逐 token 核对。Wiki 使用去掉合成前缀和补齐位的原文，LAMBADA 包括目标词，不拼接训练窗口。整篇或整窗命中数在以下四档均为 0，不能据此宣称无泄漏。

| 步数 | 有片段重合的 Slim 窗 / 2,000 | Wiki 篇 / 62 | LAMBADA 篇 / 5,153 |
|---:|---:|---:|---:|
| 220 | 35 | 0 | 1 |
| 954 | 66 | 0 | 1 |
| 3,815 | 140 | 1 | 1 |
| 11,444 | 192 | 3 | 2 |

前三档仅 1 篇 LAMBADA 命中，匹配片段最长 68 个 token，至多涉及 2 种不同 token。3B 新增第 2 篇，匹配片段最长 60 个 token，至多 41 种不同 token。维持原评测口径，另报剔除重合 Slim 窗的敏感性分析。训练集内输入去重和跨集合文本重合是两项不同的检查。

### c.4 调度与长跑运维

- **LR 日程**:`lr_at`(core.py L147-152)按**总 steps** 余弦:warmup 线性到 peak,随后余弦降到 `peak*min_lr_ratio`。放大 token 时**必须重设 `--steps`**(日程随之整体拉伸),不能用 954 步日程截断续跑。
- **warmup**：本轮所有预算均固定 25 步，保持定稿版裁剪规则的切换步号。延长预热会改变裁剪期，不与峰值学习率混调。
- **min_lr_ratio**:默认 0.03;token 增大后末段更长,是否需保持/提高待筛选。
- **checkpoint**:`--save-every`(默认 200)、`--keep-checkpoints`(默认 2,终步 ckpt 计入保留数量,train.py L388-419)。1B(3815 步)建议 `--save-every 250–500`,3B(11444 步)建议 500;`--keep-checkpoints` ≥3(3B 单次中途失败损失小时数)。每个 checkpoint 含 FP32 权重+优化器,磁盘按 149M×(权重+动量)估算,接手时 8818/8819 可用 147G/111G，实测每个 34L 检查点约 1.21 GiB（权重约 570 MiB、训练状态约 670 MiB）。
- **resume**:train.py L285-312 校验 `policy.json`,除源码哈希外**全部相等**(含 `steps`、`warmup`、`peak_lr`、数据 manifest 前缀哈希),否则报 diffs;故**不能中途改 steps/LR 日程再续跑**;仅 `--allow-code-change` 可忽略源码哈希。引擎记录 `rank_input_sha256`,续跑校验 `global_index`。故障恢复:从最近 ckpt `--resume <checkpoint-目录> --output <新目录>`后,与不中断的同 seed 小步数对比 loss 逐位一致作为回归门(Exp 02/03 已做过 4 步 vs checkpoint-2 bit-exact)。
- **长跑稳定性监控**:每步日志含 `raw_grad_norm`、`max_abs_grad`、`clip_threshold`、`grad_norm_ema`、`lr`、`loss`。(i) grad guard:`hard_raw_grad_norm=hard_max_abs_grad=1000`(train.py L178-179),超限/非有限即 `error_if_nonfinite` 中止;(ii) spike:关注 raw_grad_norm 相对 EMA 突增(clip 上限 5)与 loss 突升,记录步号;(iii) `res_xm/xf/ffn/hist/out_scale` 标量每 N 步汇总各层均值(同 Exp 10 `scalar_summary`),以同预算对照的各自均值及层间范围判断漂移，不要求五个分支都落在同一区间;(iv) `h_out_rms`(隐状态输出 RMS)若有记录须监控其漂移。出处为服务器 `runs/v6_deep_mri.py` 的 `depth_profile`，按每层输出去掉前 64 位后求均方根，非训练日志字段。
- **长度外推**:训练长 seq 仍为 1024,不变。

### c.5 LR 调参与 token 放大的关系

- 最优 peak LR / WD / warmup 通常随 token 预算变化(更长训练倾向更低 LR、WD 的作用更强),**0.25B 的最优值不保证适用于 1B/3B**,这是推断,不是已证事实。
- 分阶段:**0.25B**(按当前规则只做峰值 LR 二分,先 12L 短筛后 34L)→ 取 1–2 个候选外推到 **1B**(A/B 两臂各一)→ 胜者上 **3B**。每阶段结束均做**全 6 数据集评测 + Deep MRI**,并持续监控 **Needle d~2020** 与 **IntIdx(acc)**(注意 IntIdx 主口径 acc_norm,见 (e);此处按委托方要求同时看 acc)。
- 每阶段保留 `v6-init965` 同日程控制组(同 seed、数据前缀、steps 重设)。

### c.6 红线(沿用 (d),并加)

token 放大时**不得改架构、改评测协议、改数据顺序假设**(顺序采样、global_index 校验、前缀嵌套、不重复);不得为凑数据循环重复样本而不标注;调参与结构变更不混。

## (d) 红线

**Iris 四原则**
1. 纯对角多槽递推;**不得**引入 RWKV token-shift、Householder、DeltaNet、attention、key EMA(H4–7 RBW 均值 EMA)。
2. 严格 `read_before_write`。
3. `out_proj` 与 `history_proj` 严格解耦(合并已证伪,+90.6 PPL)。
4. `CausalSplitProjection` 三返回值契约;核心模块名稳定。

**兼容性**:所有新 flag 必须 opt-in,默认值保持 v6/v5/v4/v3 checkpoint 兼容。**不得破坏现有 v6 代码路径与官方命令结果;改动前后同 seed 小步数 loss 逐位一致作为回归门。**

**已证伪、不重试**(出处核对;exp-07/09/10 均为 `docs/` 下文件):
- Soft-LayerNorm:Exp 09 `V5_1`(L74)、结论表 L111。
- 全 8 头 1 槽 DC:Exp 09 `V5_1`(L74,+10.79 PPL)。
- softplus erase:Exp 09 `V5_3b`(L76)、L113。
- 删/缩 decay_lora:Exp 09 `V5_3a`/`V5_5b`/`S2_2`/`S2_6`(L72-73,L114)。
- 跨头稠密 state gate:Exp 09 `S2_2`/`S2_6`(L85,L115)。
- out_gate_rank 128:Exp 09 `S2_9`(L90,700.37 劣于基线)与 `V5_5b`(L72)——证据为 "og128 未带来收益"(与 vg/taper 等同变),非孤立单因素判决。
- bipolar 128 槽:Exp 09 `V5_2`/`S2_5`(L75,L92,L117)。
- value_gate_rank>64:Exp 09 `S3_2/3/4`(L98,L105,L118)。
- x_init=0.78:Exp 10 `S3_10`(L140,L156);key_ema:Exp 10 `V6_3`(L91)、Stage 2 一票否决(L97)。
- **词嵌入锚点**（原清单 `x0_anchor`，实际命名 `res_x0 * x0`）与**撤掉 S3b** 均有直接反例。[Exp 10](exp-10-iris-1c-v6-025b.md) 的 12L、`x_init=0.85`、`taper=0.50` 对照 `S3_6` 为 Wiki 430.44 / Slim400 126.54。加锚点 `S3_7` 为 453.02 / 132.73，撤掉 S3b 的 `S3_8` 为 441.85 / 128.91。已核 8818 `runs/v6_s3_8818.jsonl` 和 8819 `runs/v6_s3b_8819.jsonl`。结论限于这组受控实验。

**引擎不变量**(逐条对照代码):
- FP32 参数:`training/core.py` 要求 FP32(见 core.py fingerprint 与 optimizer 构造);BF16 AMP 且 `loss_scale=1.0`:engine.py L25-26;无 TF32:train.py L462-463;优化器在 autocast 外:engine.py L102-103。
- 顺序采样 + `global_index` 校验:engine.py L55-61(`expected_start=step*effective_batch+rank*local`,`indices_ok`);数据清单哈希:training/data.py L146-181(`manifest_hash`/`manifest_prefix_hash`)。
- **label shift 在模型内**:引擎传 `labels=input_ids`(engine.py L59 校验 `x==y` 且 `y[:,1:]` 无 -100),模型 `labels_shifted=False` → `offset=1`(modeling_iris.py L819、L1078、L1734)。✓
- **resume 哈希**:train.py L285-312 读取 `policy.json`,除 `source`(源码哈希)外必须与当前 policy 完全相等,否则报 diffs;仅 `--allow-code-change`(L43)可忽略源码哈希差异;engine.py L142 记录 `rank_input_sha256`;core.py `fingerprint`(L9-15)为参数 SHA-256。✓
- **"无 host sync"需限定范围**:Exp 10 L191 的"0 host syncs"指 **Triton 核/模型前向内部**(模型 forward 与 causalKernelMixer 内 grep 无 `.item()/.cpu()/synchronize`)。**引擎本身每步有同步**:engine.py L48/51/128/161 `cuda.synchronize`,L70 `valid=...item()`、L87-88 `norm/maximum .item()`、L134 `loss_sum.item()`。勿把"无 host sync"理解为训练循环无同步。
- `optimizer_groups_cover_all`、确定性、无 spill 回退:前者见 core.py(每参数恰一组);spill 数据见 Exp 10 L191(35 核/424 特化 0 spills)。

**token 放大(1B/3B tokens)追加红线**:不得改架构、评测协议、数据顺序假设;数据不足不得无标注重复样本。

**流程**:调参与结构变更不混;同数据/seed/schedule;/tmp 卫生;不 push `.github/workflows`;代码改动走 实现者 → 独立审查 PASS;文档走 写作 → 审查 PASS;推送走代理 `127.0.0.1:7890`。

## (e) 评测协议

- token 放大各阶段(0.25B/1B/3B)均用同一协议评测(6 数据集 + Deep MRI,监控 Needle d~2020 与 IntIdx),不得更换口径。
- 6 数据集:WikiText-2、Slim Val、LAMBADA、HellaSwag、ARC-E/C、PIQA 等,口径见 Exp 10(Wiki 62 篇、Slim 2000 窗、LAMBADA 5153 篇 FP32)。
- OpenSLM:`IntIdx_no-AM = (4H + 2E + 2C + 6P − 500)/9`,**acc_norm 为主、acc 为参考**(已按 v6-init965 数据复算吻合)。
- lm_eval 命令:

```
lm_eval --model hf --model_args pretrained=<repo>,trust_remote_code=True,dtype=bfloat16 \
  --tasks hellaswag,arc_easy,arc_challenge,piqa --num_fewshot 0 --batch_size 32
```

- 文档 / Pages 同步:更新 `docs/exp-*.md` 时同步 `docs/index.html`、`docs/README.md`、`README.md` 表格。核实结果:`docs/index.html` 为 Pages 站点(README 徽章指向 liu-xiaoyan97.github.io/iris-v2;`index.html` 含 Exp 10 链接与 v6-init965 KPI 卡,L451-470);`docs/README.md` 有 Gen 7 行(L54)与 B20–B24 条目(L80-89);历史提交信息明确写 "sync Pages"(9530a38、a571f8f)。仓库无 `.github/workflows`(无 Actions 部署),Pages 来源分支/目录设置(推测 main:/docs)在仓库外的 GitHub 设置里,本地无法核实。

## 附录:参数放大(非当前目标)

> 以下是把**模型参数**放大到约 1B/3B 的旧调研(用户已澄清当前目标是放大训练 token 量,非参数);数据保留备查。其中"数据"一节以 c.3 为准。

**保持不变**:`head_dim=64`、`num_slots=64`(SM80 tile 已验证)。

**Triton fast path 限制(已核实):**
- `num_slots ≤ 128` 且 `head_dim ≤ 128`(causalKernelMixer.py L8895-8896、L9907-9908)。
- `local_kernel_size` 在 1..8(L9297、L9917)。
- 融合 LN 需 hidden ≤ 4096(modeling_iris.py L708/728/762)。

**配置约束:** `mixer_dim % heads == 0`(head_dim 一致性检查,modeling L1306-1310);v5 相关开关要求偶数头(L1388/1401/1411 `heads % 2`);`use_state_aware_out_gate` 要求 `out_gate_rank>0` 且 `out_gate_rank % heads == 0`(L1418-1424);`muon_chunks` 须整除对应参数第 0 维(core.py L93 `shape[0] % gate_chunks == 0`)。

**retention prior**:`head_stratified` 的分带表**只在 8 头硬编码**(causalKernelMixer.py L9625),1 头特殊,其他头数走 generic 公式(`log_span=ln2048*min(0.75,1.5/heads)` 起)。换头数 = **新的设计决策**,须单独消融。

**residual_x_init 深度律**:0.965^(2·34)=exp(−2.42)≈0.0887(Exp 10 同值),即 `x_init=exp(−2.42/(2L))`**这是设计假设,不是已证规律**。现有全部数据点(Exp 10 + 服务器 `runs/probe_34l_xscale.py` 与 `v6_s*_88xx.jsonl` 中无其他深度的 x_init 扫描):① 34L 双向探针:x_init=1.0 → 954 步后收敛到 0.972;x_init=e^(−3.8/68)≈0.9457 → 回弹到 0.961;定稿 34L 完训的主干 `res_xm/xf` 均值为 0.9735 / 0.9439，三条支路各有不同量级;② 12L(220 步)冠军 x_init=0.85(0.85^24=e^(−3.9)),0.78 过阻尼变差(+62 PPL),**未测 0.90/0.95**。由②,12L 的"最优总保持率"≈e^(−3.9),而 34L 采用 e^(−2.42),二者常数不同,故 `exp(−2.42/(2L))`(给 12L 会得 0.904,与 12L 已测的 0.85 不一致/未被测过)**不能当规律用**。**若要在新深度上定初值,需重新探针(具体步骤)**:(i) 固定 `--residual-x-init` 候选 {1.0, exp(−2.4/(2L)), exp(−3.9/(2L)), 0.85},用目标深度/宽度的真实 LR 日程跑完整 schedule(或 ≥25% 步数)、严格 1x LR;(ii) 记录完训 `res_xm/xf` 各层均值(同 Exp 10 `scalar_summary`)——自然吸引子 s_x 即最优初值参考;(iii) 以 Wiki/Slim/LAMBADA 选优,并保留 1.0 对照;(iv) 上界(1.0)与下界探针都要跑。换深度需重做双向探针(x_init 偏高/偏低都测,Exp 10 已见 0.78 过阻尼 U 型谷)。

**各 rank**(decay_lora、out_gate、value_gate 等)随宽度缩放需重新决定;`value_gate_rank>64` 已证伪(见 d),不要盲目放大。

**候选配置(2026-12-27 于 8818 用 `IrisConfig`+meta device 实测 `count_params`;其余 flag 同 v6-init965,tied embedding,V=50257)**:

| 目标 | 配置 | 参数量 |
|---|---|---|
| ~1B(推荐) | 32L, d1536, H24, inter4096, og96 | **1,084,746,144** |
| ~1B | 36L, d1536, H24, inter4096 | 1,210,714,068 |
| ~1B | 32L, d1536, H24, inter4608 / 6144 | 1,160,243,616 / 1,386,736,032 |
| ~3B(推荐 A) | 36L, d2560, H**40**, inter6912, **og160** | **3,283,857,044**(og120:3,276,334,484) |
| ~3B(推荐 B) | 28L, d3072, H48, inter6144, og96 | **3,111,628,620** |
| ~3B | 32L, d3072, H48, inter6144, og96 | 3,534,146,208 |
| 偏大 | 32L d3072 H48 inter8192 / 36L d2560 H40 inter8192 og160 | 4,138,125,984 / 3,637,751,444 |

**重要约束(实测发现)**:H=40 时 `out_gate_rank` 必须被 40 整除,默认 96 会在构造时报错(`use_state_aware_out_gate ... out_gate_rank divisible by num_attention_heads`),须改 og=120/160;H=48 时 96 可用。1B 候选的 inter=4096 约为 2.67d(34L 基线为 2.63d)。注意 `ffn_taper_ratio` 为等参重分配,不改总参数量(12L 实测)。

**核函数可行性实测(单卡 A800 GPU0,空闲 17MiB;FP32 权重 + BF16 autocast;mb=4,T=1024;仅 L=2/4 层级 fwd+bwd,每步 3 次均值)**:全部命中 `use_v5_band_fast` Triton 路径——运行期 wrap `CausalSplitProjection._project_band_fast`,每个前向调用数 = 层数(L=2→2,L=4→4),无回退、无报错、loss 有限(10.825)。

| 配置 | L | 参数量 | 峰值显存 | step | tok/s |
|---|---|---|---|---|---|
| 1B (d1536,H24,i4096) | 2 | 139,986,714 | 2.27 GiB | 0.039 s | 105,455 |
| 1B | 4 | 202,970,676 | 3.52 GiB | 0.065 s | 63,268 |
| 3B-A (d2560,H40,i6912,og160) | 2 | 303,644,538 | 4.12 GiB | 0.061 s | 67,219 |
| 3B-A | 4 | 478,951,156 | 6.55 GiB | 0.091 s | 44,901 |
| 3B-B (d3072,H48,i8192,og96) | 2 | 403,013,034 | 5.22 GiB | 0.078 s | 52,765 |
| 3B-B | 4 | 652,020,564 | 8.30 GiB | 0.119 s | 34,337 |

(3B-B 实测用 inter8192(层更重,每层≈1.5 GiB/21 ms),推荐 B 用 inter6144 会略轻。1B 4L = 2L + 2 层:每层增量 ≈0.63 GiB / 13 ms;3B-A 每层 ≈1.2 GiB / 15 ms,均为 mb=4 的前向+反向,**不含优化器、数据加载与 DDP**。)

**外推(仅为估算,未整模型实测)**:1B 32L 整模型 mb=4 约 0.4–0.45 s/step(≈9–10k tok/s/卡,未含 optimizer);3B-A 36L 约 0.55–0.65 s/step。**显存**:3B 的 FP32 权重+梯度+Muon 动量 ≈ 3.28B×12 B ≈ 39 GB(Adam 标量/AdamW 另计),加激活(≈1.2 GiB/层/mb4 ×36 ≈ 43 GiB)后单卡 80 GB 非常紧,需 `--recompute-blocks`、更小微批;若采用 DDP 则权重全复制(无 ZeRO/FSDP),3B 全量训练的显存须实际整模型测试。**未测**:spill/占用(寄存器)的编译器级审计、三向 parity、整模型显存。

**数据**：以 c.3 的连续分片核验结果为准。

**系统**:DDP、`--recompute-blocks`(默认 0)、微批大小均需按显存重估。仅有 A800×2(端口 8818、8819);**严禁触碰 gpu02**。

**分阶段**:150M → 400M → 1B → 3B。1B/3B 内核:已实测 fast path 在 d1536/2560/3072 下可触发、fwd+bwd 无报错(见上表);寄存器 spill/占用与三向 parity(串行、chunkwise、融合)仍未审计,训练前须先做。

## 待核项与证据边界

1. 8819 的 1B 与 3B 前缀复核：已完成。`data-1b / data-3b` 的 `verified.json` 与 8818 的 `prefix_manifest`、`row_digest`、`cursor`、`unique_inputs`、`data_manifest` 全部一致，输入逐行相同，故 8818 的重合与评测集交集检查同样适用。过滤重写分片的文件字节摘要不同仅来自 pyarrow 版本，见 c.3。
2. 峰值 LR 的 12L 二分结果、34L 复核及各预算的实测吞吐和耗时。当前固定 warmup、WD 等其他超参，不推断它们的最优值。
3. GitHub Pages 的实际发布源未读取，仓库内的站点文件不等同于线上设置。
4. 附录所述跨深度初值规律、参数放大的整模型显存和内核审计均未验证，不属于本轮 token 放大任务。
