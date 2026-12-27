# 交接文档:Iris-1C-v6 超参调优与 1B/3B 扩展

> 面向:接手的 LLM 工程师(GPT)。基于 `HEAD=9530a38`。数字/行号已对照 `train.py`、`training/core.py`、`training/engine.py`、`training/muon.py`、`models/modeling_iris.py`、`models/utils/causalKernelMixer.py` 与 [Exp 10](exp-10-iris-1c-v6-025b.md) 核实;第二轮核查(服务器 8818 实测 + 读码)已将原"未验证"标注全部消解为实测/出处;仍无法确证的事项集中列于文末"仍无法确证"。本文档只含文档改动,未改任何代码。

## (a) 现状与官方复现命令

官方模型 `v6-init965`(Gen 7,34L,`149,171,802` 参数,严格 `1x LR`),详见 Exp 10。

服务器脚本 `/home/sl/iris-v2/runs/launch_1c_v6_planA_34l.sh`(已于 8818 读取全文;本仓库内无此脚本)训练段完整 flags:

```
python -u train.py --data $DATA(data-025b) --output $OUT --steps 954 --warmup-steps 25 \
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

数值取自 Exp 10 L212-227 总表,并与 `lmeval_history_12models.json` 的 `acc_norm` 逐项对齐(12 模型全部吻合;IntIdx 复算亦吻合)。唯一的"—"(RWKV-7 native 的 Slim Val)在 Exp 10 总表中本身即为 "—",无数据。用 HS/E/C/P 复算 v6-init965:(4·26.77+2·32.49+2·21.76+6·57.78−500)/9 = 6.918 ✓。未归一化 `IntIdx(acc)` 为 5.24(ARC-C acc 16.38% vs acc_norm 21.76%),故主口径用 acc_norm。

## (b) 超参调优计划

**现状(已核实,`training/core.py`、`training/engine.py`):**
- 优化器 `CountedMuon`(Muon + AdamW),`make_optimizer` 在 core.py L34。momentum 0.95、nesterov、ns_steps 5 为 `Muon` 默认(`training/muon.py` L93-95);实际取值由 `p["optimizer"]` 传入。
- param groups(core.py):`hidden_muon`(lr_scale=`hidden_lr_multiplier`=2,wd,`muon_chunks=1`)、`gate_muon`(同 lr_scale,`muon_chunks=gate_chunks`,`decay_lora_rank>0` 时 2 否则 3,L43)、`local_muon`(lr_scale 1,wd)、`adamw`(lr_scale 1,**wd=0**)。embedding / lm_head、retention_prior 及 v5/v6 标量(`r_bias, w_bias, replenish_scale_h47, state_gate_w, state_energy_proj.weight, res_xm/xf/ffn/hist/out_scale`)走 Adam 路径、严格 1x LR、wd 0(具体归组请读 core.py L43-100)。`optimizer_groups_cover_all` 检查:每参数恰在一组。
- 调度 `lr_at`:线性 warmup `low+(peak-low)(step+1)/warmup`,随后余弦至 `peak*min_lr_ratio`。peak 0.002、min_lr_ratio 0.03、warmup 25、wd 0.1。
- 梯度裁剪(engine.py L99-101):`ema=0.9*ema+0.1*norm`;`clip = 5.0`(step<warmup),否则 `min(5, max(1, 2*ema))`。**注意(以代码为准)**:warmup=25,steps 10–20 属 warmup 内,实际 clip=**5.0**(raw_grad_norm≈10 被截到 5);Exp 10 L338 "由 `clip=1.0` 安全截断"与 engine.py L100 不符,疑为 Exp 10 文字笔误(本次未改 Exp 10,仅在此注明并报告;步级日志未逐行复核,故不断言历史 run 的实际 clip 值,但代码逻辑确定)。
- v6 **严格 1x LR 从未调过**(`S2_18` 仅在 12L 上探过标量 15x)。Exp 10 记载 `v6-init965` 在 warmup 的 steps 10–20 `raw_grad_norm≈9.89–10.19`,随后回落 ~0.4(取自 Exp 10 L338,未独立复算)。

**调参顺序**(一次只改一个因素):peak LR → warmup → min_lr_ratio → weight_decay → 分组 LR 倍率(hidden_lr_multiplier 等) → 标量组 LR → 动量 / NS 步数 → batch。

**流程:**
1. 先用 12L 短筛(220 步)。**纠正**:"57.7M"是 **tokens**(220×256×1024≈57.7M,Exp 10 L76/78 写作 `12L / 57.7M tokens`),不是参数量。12L(d512,H8,M64,inter1344)参数量经 meta device 实测 = **69,257,308 ≈ 69.26M**(与 Exp 10 一致;`ffn_taper_ratio` 取 1/3、0.5、0.6 均为等参,同为 69,257,308)。
2. 有希望者再上 34L / 0.25B(954 步)确认。
3. **控制组**:每轮重跑 `v6-init965` 同 seed/数据/日程。
4. 评判:6 数据集 + Slim + OpenSLM + Deep MRI;**ARC-E 与 ARC-C 分列**,不合并。
5. 调参中不混入结构变更。

## (c) 推至 1B / 3B

**保持不变**:`head_dim=64`、`num_slots=64`(SM80 tile 已验证)。

**Triton fast path 限制(已核实):**
- `num_slots ≤ 128` 且 `head_dim ≤ 128`(causalKernelMixer.py L8895-8896、L9907-9908)。
- `local_kernel_size` 在 1..8(L9297、L9917)。
- 融合 LN 需 hidden ≤ 4096(modeling_iris.py L708/728/762)。

**配置约束:** `mixer_dim % heads == 0`(head_dim 一致性检查,modeling L1306-1310);v5 相关开关要求偶数头(L1388/1401/1411 `heads % 2`);`use_state_aware_out_gate` 要求 `out_gate_rank>0` 且 `out_gate_rank % heads == 0`(L1418-1424);`muon_chunks` 须整除对应参数第 0 维(core.py L93 `shape[0] % gate_chunks == 0`)。

**retention prior**:`head_stratified` 的分带表**只在 8 头硬编码**(causalKernelMixer.py L9625),1 头特殊,其他头数走 generic 公式(`log_span=ln2048*min(0.75,1.5/heads)` 起)。换头数 = **新的设计决策**,须单独消融。

**residual_x_init 深度律**:0.965^(2·34)=exp(−2.42)≈0.0887(Exp 10 同值),即 `x_init=exp(−2.42/(2L))`**这是设计假设,不是已证规律**。现有全部数据点(Exp 10 + 服务器 `runs/probe_34l_xscale.py` 与 `v6_s*_88xx.jsonl` 中无其他深度的 x_init 扫描):① 34L 双向探针:x_init=1.0 → 954 步后收敛到 0.972;x_init=e^(−3.8/68)≈0.9457 → 回弹到 0.961;完训 5 标量均值≈0.94–0.96;② 12L(220 步)冠军 x_init=0.85(0.85^24=e^(−3.9)),0.78 过阻尼变差(+62 PPL),**未测 0.90/0.95**。由②,12L 的"最优总保持率"≈e^(−3.9),而 34L 采用 e^(−2.42),二者常数不同,故 `exp(−2.42/(2L))`(给 12L 会得 0.904,与 12L 已测的 0.85 不一致/未被测过)**不能当规律用**。**若要在新深度上定初值,需重新探针(具体步骤)**:(i) 固定 `--residual-x-init` 候选 {1.0, exp(−2.4/(2L)), exp(−3.9/(2L)), 0.85},用目标深度/宽度的真实 LR 日程跑完整 schedule(或 ≥25% 步数)、严格 1x LR;(ii) 记录完训 `res_xm/xf` 各层均值(同 Exp 10 `scalar_summary`)——自然吸引子 s_x 即最优初值参考;(iii) 以 Wiki/Slim/LAMBADA 选优,并保留 1.0 对照;(iv) 上界(1.0)与下界探针都要跑。换深度需重做双向探针(x_init 偏高/偏低都测,Exp 10 已见 0.78 过阻尼 U 型谷)。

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

**外推(仅为估算,未整模型实测)**:1B 32L 整模型 mb=4 约 0.4–0.45 s/step(≈9–10k tok/s/卡,未含 optimizer);3B-A 36L 约 0.55–0.65 s/step。**显存**:3B 的 FP32 权重+梯度+Muon 动量 ≈ 3.28B×12 B ≈ 39 GB(Adam 标量/AdamW 另计),加激活(≈1.2 GiB/层/mb4 ×36 ≈ 43 GiB)后单卡 80 GB 非常紧,需 `--recompute-blocks`、更小微批;当前 DDP 为全复制(无 ZeRO/FSDP),3B 全量训练的显存须实际整模型测试。**未测**:spill/占用(寄存器)的编译器级审计、三向 parity、整模型显存。

**数据**:现仅有 0.25B tokens 的 shards,1B/3B 需要新数据 shards(`RankBatchSampler` 要求 `total ≥ steps*global_batch`,core.py)。

**系统**:DDP、`--recompute-blocks`(默认 0)、微批大小均需按显存重估。仅有 A800×2(端口 8818、8819);**严禁触碰 gpu02**。

**分阶段**:150M → 400M → 1B → 3B。1B/3B 内核:已实测 fast path 在 d1536/2560/3072 下可触发、fwd+bwd 无报错(见上表);寄存器 spill/占用与三向 parity(串行、chunkwise、融合)仍未审计,训练前须先做。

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
- **本次在 Exp 07–10 中找不到出处**:`x0_anchor`(全文无此词)、"删 S3b"(Exp 10 仅 `S3_2` 为"无 S3b"的对照,L132,不是被证伪的"删除"假设)。这两项仅来自委托方清单,如实标注为"出处待补"。

**引擎不变量**(逐条对照代码):
- FP32 参数:`training/core.py` 要求 FP32(见 core.py fingerprint 与 optimizer 构造);BF16 AMP 且 `loss_scale=1.0`:engine.py L25-26;无 TF32:train.py L462-463;优化器在 autocast 外:engine.py L102-103。
- 顺序采样 + `global_index` 校验:engine.py L55-61(`expected_start=step*effective_batch+rank*local`,`indices_ok`);数据清单哈希:training/data.py L146-181(`manifest_hash`/`manifest_prefix_hash`)。
- **label shift 在模型内**:引擎传 `labels=input_ids`(engine.py L59 校验 `x==y` 且 `y[:,1:]` 无 -100),模型 `labels_shifted=False` → `offset=1`(modeling_iris.py L819、L1078、L1734)。✓
- **resume 哈希**:train.py L285-312 读取 `policy.json`,除 `source`(源码哈希)外必须与当前 policy 完全相等,否则报 diffs;仅 `--allow-code-change`(L43)可忽略源码哈希差异;engine.py L142 记录 `rank_input_sha256`;core.py `fingerprint`(L9-15)为参数 SHA-256。✓
- **"无 host sync"需限定范围**:Exp 10 L191 的"0 host syncs"指 **Triton 核/模型前向内部**(模型 forward 与 causalKernelMixer 内 grep 无 `.item()/.cpu()/synchronize`)。**引擎本身每步有同步**:engine.py L48/51/128/161 `cuda.synchronize`,L70 `valid=...item()`、L87-88 `norm/maximum .item()`、L134 `loss_sum.item()`。勿把"无 host sync"理解为训练循环无同步。
- `optimizer_groups_cover_all`、确定性、无 spill 回退:前者见 core.py(每参数恰一组);spill 数据见 Exp 10 L191(35 核/424 特化 0 spills)。

**流程**:调参与结构变更不混;同数据/seed/schedule;/tmp 卫生;不 push `.github/workflows`;代码改动走 实现者 → 独立审查 PASS;文档走 写作 → 审查 PASS;推送走代理 `127.0.0.1:7890`。

## (e) 评测协议

- 6 数据集:WikiText-2、Slim Val、LAMBADA、HellaSwag、ARC-E/C、PIQA 等,口径见 Exp 10(Wiki 62 篇、Slim 2000 窗、LAMBADA 5153 篇 FP32)。
- OpenSLM:`IntIdx_no-AM = (4H + 2E + 2C + 6P − 500)/9`,**acc_norm 为主、acc 为参考**(已按 v6-init965 数据复算吻合)。
- lm_eval 命令:

```
lm_eval --model hf --model_args pretrained=<repo>,trust_remote_code=True,dtype=bfloat16 \
  --tasks hellaswag,arc_easy,arc_challenge,piqa --num_fewshot 0 --batch_size 32
```

- 文档 / Pages 同步:更新 `docs/exp-*.md` 时同步 `docs/index.html`、`docs/README.md`、`README.md` 表格。核实结果:`docs/index.html` 为 Pages 站点(README 徽章指向 liu-xiaoyan97.github.io/iris-v2;`index.html` 含 Exp 10 链接与 v6-init965 KPI 卡,L451-470);`docs/README.md` 有 Gen 7 行(L54)与 B20–B24 条目(L80-89);历史提交信息明确写 "sync Pages"(9530a38、a571f8f)。仓库无 `.github/workflows`(无 Actions 部署),Pages 来源分支/目录设置(推测 main:/docs)在仓库外的 GitHub 设置里,本地无法核实。

## 仍无法确证(核查后剩余)

1. GitHub Pages 的来源设置(分支/目录)——仅存在于 GitHub 仓库设置。
2. `x0_anchor`、"删 S3b" 两项证伪的原始出处(Exp 07–10 无)。
3. Exp 10 L338 "clip=1.0" 是否为笔误(代码逻辑确定为 5.0;历史 run 的逐步 clip 日志未复核)。
4. 1B/3B 整模型显存/吞吐、spill/占用、三向 parity(仅做了 L=2/4 层级 fwd+bwd 并外推)。
5. 深度律:除 12L 与 34L 外无其他深度数据,按上文步骤重探针。
