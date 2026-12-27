# 交接文档:Iris-1C-v6 超参调优与 1B/3B 扩展

> 面向:接手的 LLM 工程师(GPT)。基于 `HEAD=9530a38`。数字/行号已对照 `train.py`、`training/core.py`、`training/engine.py`、`training/muon.py`、`models/modeling_iris.py`、`models/utils/causalKernelMixer.py` 与 [Exp 10](exp-10-iris-1c-v6-025b.md) 核实;无法核实处标 **【未验证】**。本文档只含文档改动,未改任何代码。

## (a) 现状与官方复现命令

官方模型 `v6-init965`(Gen 7,34L,`149,171,802` 参数,严格 `1x LR`),详见 Exp 10。

服务器脚本 `/home/sl/iris-v2/runs/launch_1c_v6_planA_34l.sh` 的 flags(**本仓库内无此脚本,以下由委托方提供,【未验证】**,仅核实了各 flag 在 `train.py` 存在且默认值如下):

```
--steps 954 --warmup-steps 25 --effective-batch 256 --microbatch 32 --seq-len 1024 --seed 2027 \
--n-layer 34 --hidden-size 512 --num-heads 8 --num-slots 64 --intermediate-size 1344 \
--ffn-taper-ratio 0.6 ... --residual-x-init 0.965   # 其余 v5/v6 opt-in 开关("...")须以服务器脚本为准,【未验证】
```

`train.py` 默认值(已核实):`--steps 954`、`--warmup-steps 25`(L51)、`--effective-batch 256`、`--seq-len 1024`、`--seed 2027`、`--peak-lr 0.002`、`--min-lr-ratio 0.03`、`--weight-decay 0.1`、`--hidden-lr-multiplier 2.0`、`--num-slots 64`、`--local-kernel-size 4`、`--out-gate-rank 96`、`--value-gate-rank 64`、`--decay-lora-rank 64`、`--residual-x-init 1.0`;`--microbatch` 必填。`train.py` L462-463 关闭 TF32。

### 基线表(0.25B,全部取自 Exp 10)

| 模型 | Wiki2 word_ppl | Slim Val | LAMBADA acc/PPL | HS | ARC-E | ARC-C | PIQA | IntIdx(acc_norm) |
|---|---|---|---|---|---|---|---|---|
| **v6-init965(官方)** | **92.19** | **36.35** | 14.22% / 512.52 | 26.77 | 32.49 | 21.76 | 57.78 | **6.92** |
| v6-init100 | 93.09 | 36.62 | 14.73% / 499.42 | 27.17 | — | — | — | 6.36 |
| v5 Plan A | 96.39 | 37.81 | 14.46% / 513.68(PPL) | — | — | — | — | 6.18 |
| RWKV-7 native | 115.06 | — | — | — | — | — | — | 5.94 |

"—"表示本文未逐项核对(Exp 10 表格中可能有值)。用 HS/E/C/P 复算 v6-init965:(4·26.77+2·32.49+2·21.76+6·57.78−500)/9 = 6.918 ✓。未归一化 `IntIdx(acc)` 为 5.24(ARC-C acc 16.38% vs acc_norm 21.76%),故主口径用 acc_norm。

## (b) 超参调优计划

**现状(已核实,`training/core.py`、`training/engine.py`):**
- 优化器 `CountedMuon`(Muon + AdamW),`make_optimizer` 在 core.py L34。momentum 0.95、nesterov、ns_steps 5 为 `Muon` 默认(`training/muon.py` L93-95);实际取值由 `p["optimizer"]` 传入。
- param groups(core.py):`hidden_muon`(lr_scale=`hidden_lr_multiplier`=2,wd,`muon_chunks=1`)、`gate_muon`(同 lr_scale,`muon_chunks=gate_chunks`,`decay_lora_rank>0` 时 2 否则 3,L43)、`local_muon`(lr_scale 1,wd)、`adamw`(lr_scale 1,**wd=0**)。embedding / lm_head、retention_prior 及 v5/v6 标量(`r_bias, w_bias, replenish_scale_h47, state_gate_w, state_energy_proj.weight, res_xm/xf/ffn/hist/out_scale`)走 Adam 路径、严格 1x LR、wd 0(具体归组请读 core.py L43-100)。`optimizer_groups_cover_all` 检查:每参数恰在一组。
- 调度 `lr_at`:线性 warmup `low+(peak-low)(step+1)/warmup`,随后余弦至 `peak*min_lr_ratio`。peak 0.002、min_lr_ratio 0.03、warmup 25、wd 0.1。
- 梯度裁剪(engine.py L99-101):`ema=0.9*ema+0.1*norm`;`clip = 5.0`(step<warmup),否则 `min(5, max(1, 2*ema))`。**注意**:Exp 10 L338 写"由 clip=1.0 截断",与代码在 warmup 内 clip=5.0 不符;请以代码为准并复核该文字(【未验证】哪个对应实际日志)。
- v6 **严格 1x LR 从未调过**(`S2_18` 仅在 12L 上探过标量 15x)。Exp 10 记载 `v6-init965` 在 warmup 的 steps 10–20 `raw_grad_norm≈9.89–10.19`,随后回落 ~0.4(取自 Exp 10 L338,未独立复算)。

**调参顺序**(一次只改一个因素):peak LR → warmup → min_lr_ratio → weight_decay → 分组 LR 倍率(hidden_lr_multiplier 等) → 标量组 LR → 动量 / NS 步数 → batch。

**流程:**
1. 先用 12L / 57.7M 短筛(~220 步)。参数量 57.7M 为委托方给出,**【未验证】**(Exp 10 中 12L 为 69.26M 变体,配置不同)。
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

**residual_x_init 深度律**:0.965^(2·34)=exp(−2.42)≈0.0887(Exp 10 同值),即 `x_init=exp(−2.42/(2L))`(此"律"由 34L 单点外推,**【未验证】**其他深度)。12L 冠军用 0.85(Exp 10 S3_9)。换深度需重做双向探针(x_init 偏高/偏低都测,Exp 10 已见 0.78 过阻尼 U 型谷)。

**各 rank**(decay_lora、out_gate、value_gate 等)随宽度缩放需重新决定;`value_gate_rank>64` 已证伪(见 d),不要盲目放大。

**候选配置(参数量须用 meta device 实测,以下仅为候选,不是数字)**:~1B:32–36L, d=1536, H=24;~3B:d=2560–3072, H=40–48。(head_dim=64 → H=d/64。)

**数据**:现仅有 0.25B tokens 的 shards,1B/3B 需要新数据 shards(`RankBatchSampler` 要求 `total ≥ steps*global_batch`,core.py)。

**系统**:DDP、`--recompute-blocks`(默认 0)、微批大小均需按显存重估。仅有 A800×2(端口 8818、8819);**严禁触碰 gpu02**。

**分阶段**:150M → 400M → 1B → 3B。1B/3B 内核可行性**【未验证】**(寄存器/spill/占用在更大 hidden 下未测),先做 spill / 占用 / 三向 parity(串行、chunkwise、融合)审计再训练。

## (d) 红线

**Iris 四原则**
1. 纯对角多槽递推;**不得**引入 RWKV token-shift、Householder、DeltaNet、attention、key EMA(H4–7 RBW 均值 EMA)。
2. 严格 `read_before_write`。
3. `out_proj` 与 `history_proj` 严格解耦(合并已证伪,+90.6 PPL)。
4. `CausalSplitProjection` 三返回值契约;核心模块名稳定。

**兼容性**:所有新 flag 必须 opt-in,默认值保持 v6/v5/v4/v3 checkpoint 兼容。**不得破坏现有 v6 代码路径与官方命令结果;改动前后同 seed 小步数 loss 逐位一致作为回归门。**

**已证伪、不重试**:Soft-LayerNorm、全 8 头 DC、softplus erase、删/缩 decay_lora、跨头稠密 state gate、out_gate_rank 128、bipolar 128 槽、value_gate_rank>64、x0_anchor、x_init=0.78、删 S3b、key_ema。(Exp 10 已核到:key_ema、x_init=0.78;其余依委托方清单,逐项以 Exp 07–10 为准,【部分未逐项核对】。)

**引擎不变量**(已核实处):FP32 权重/梯度/优化器态(core.py 要求 FP32 参数);BF16 AMP 且 `loss_scale=1.0`(engine.py L25-26);无 TF32(train.py L462-463);顺序采样 + `global_index` 校验(core.py `RankBatchSampler`;engine.py L57);label shift 在模型内;`optimizer_groups_cover_all`;resume 策略哈希;无 host sync / spill 回退;确定性。(其中"label shift 在模型内、resume 哈希、无 host sync"未在本次逐行核对,【未验证】。)

**流程**:调参与结构变更不混;同数据/seed/schedule;/tmp 卫生;不 push `.github/workflows`;代码改动走 实现者 → 独立审查 PASS;文档走 写作 → 审查 PASS;推送走代理 `127.0.0.1:7890`。

## (e) 评测协议

- 6 数据集:WikiText-2、Slim Val、LAMBADA、HellaSwag、ARC-E/C、PIQA 等,口径见 Exp 10(Wiki 62 篇、Slim 2000 窗、LAMBADA 5153 篇 FP32)。
- OpenSLM:`IntIdx_no-AM = (4H + 2E + 2C + 6P − 500)/9`,**acc_norm 为主、acc 为参考**(已按 v6-init965 数据复算吻合)。
- lm_eval 命令:

```
lm_eval --model hf --model_args pretrained=<repo>,trust_remote_code=True,dtype=bfloat16 \
  --tasks hellaswag,arc_easy,arc_challenge,piqa --num_fewshot 0 --batch_size 32
```

- 文档 / Pages 同步:更新 `docs/exp-*.md` 时同步 `docs/index.html`、`docs/README.md`、`README.md` 表格(具体 Pages 部署细节【未验证】)。
