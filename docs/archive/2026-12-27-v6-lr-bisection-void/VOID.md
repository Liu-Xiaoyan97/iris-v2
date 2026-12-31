# 旧记录作废声明（VOID）：v6 12L/34L 峰值 LR 二分调优与 1B/3B 放大

> **⚠️ 全部作废 — 仅历史归档，不参与任何决策。**
>
> 归档日期：**2026-12-27**（用户指令日期：2026-12-27，北京时间）。
> **用户指令**：旧 12 层 / 34 层峰值 LR 二分记录**全部作废**，改用 **μP `d_model=128` × 1B token × 7 次 LR 快筛**；交接文档尽量精简。
> 本目录下的旧 handoff 快照、旧 Exp 11 报告、指标 CSV、数据清单与旧脚本副本**仅作历史存档**，不参与任何选择，不沿用旧最优 LR（含 0.003875 / 0.004 等）或旧 0.25B 结论作为新区间起点或参照，不将其作为当前活跃文档/推荐结果。

## 当前有效文档与台账

- 当前正式交接：[docs/HANDOFF-v6-tuning-and-scaling.md](../../HANDOFF-v6-tuning-and-scaling.md)
- 新方案完整规划：[runs/mup-plan/PLAN.md](../../../runs/mup-plan/PLAN.md)
- 新结果登记：handoff「进展记录」节、`runs/mup-plan/RUNS.json`、`runs/v6-tune-20261227/mup-metrics.csv`（新实验编号由主控另行确定，不回填旧 Exp 11 数据）
- 活跃实验总览：[docs/README.md](../../README.md)（旧 Exp 11 活跃表格与链接已移除，v6 定稿模型历史 KPI 保留）

## 归档清单（原文快照，未改写）

| 归档文件 | 来源 | 说明 |
|---|---|---|
| `HANDOFF-v6-tuning-and-scaling.md` | 归档时工作区旧 `docs/HANDOFF-v6-tuning-and-scaling.md`（基于 `ff72ba7`，含归档前未提交的 12L/34L 进展） | 旧交接原文快照，已作废；当前请读活跃 handoff |
| `exp-11-v6-tuning-and-scaling.md` | 旧 `docs/exp-11-v6-tuning-and-scaling.md` | 旧 Exp 11 报告（12L 二分、34L 确认、多轴复核），已作废 |
| `exp-11-v6-metrics.csv` | 旧 `docs/exp-11-v6-metrics.csv` | 旧指标与校验摘要，已作废 |
| `exp-11-v6-data.json` | 旧 `docs/exp-11-v6-data.json` | 旧数据核验清单，仅历史存档，不作为新决策依据 |
| `scripts/report.py`、`scripts/monitor.py`、`scripts/trial.sh`、`scripts/official.sh` | 旧 `runs/v6-tune-20261227/`（实施前备份） | 旧二分调优脚本副本，仅历史参考，禁止用于新实验 |
| `SHA256SUMS` | 归档时计算 | 本目录文件校验和 |

> 归档文件保留原文，文件内指向原 `docs/` 的旧相对链接可能失效；请以本 `VOID.md` 与当前活跃 docs 为准。

## 原始日志与证据位置（未删除）

- 本地 `runs/v6-tune-20261227/metrics.csv`、`latest.txt`、`evidence/*`、旧 run 输出与日志：原样保留，全部视为作废旧记录。
- 旧脚本完整备份（7 个文件，含 `collect.sh`、`sync_docs.py`、`verify_docs.py`）：`runs/archive/20261227-v6-lr-bisection-void/local/`（原样保留，sha256 与备份时一致）。
- 服务器 8818 / 8819 的 `/home/sl/iris-v2/runs/v6-tune-20261227/` 原始 run 目录与证据：原样保留，不删除；不参与新决策。
- 旧 1B / 3B 数据核验文件（`data-1b/verified.json` 等）保留；新方案仅使用 `runs/v6-tune-20261227/data-1b` 并按新 handoff 口径核对。
