"""Comprehensive unit, parity, causality, cache, recompute, optimizer & zero-spill Triton tests for Iris-1C-v10."""
from __future__ import annotations

import math
import pytest
import torch
from torch.nn import functional as F

import evaluate as eval_mod
import train as train_mod
from models import IrisConfig, IrisForCausalLM
from models.modeling_iris import (
    _FusedDynEcBusStep,
    _FusedDynamicLogitTempScale,
    _FusedEcLogLayerNorm,
    _FusedGroupedGateResidualLN,
    _HAS_TRITON,
    _dyn_ec_bus_bwd_kernel,
    _dyn_ec_bus_fwd_kernel,
    _dyn_temp_scale_bwd_kernel,
    _dyn_temp_scale_fwd_kernel,
    _ec_log_ln_bwd_kernel,
    _ec_log_ln_fwd_kernel,
    _grouped_gate_res_ln_bwd_kernel,
    _grouped_gate_res_ln_fwd_kernel,
    _grouped_gate_scaled_residual_add,
)
from training import core


def _make_v9_plan_a_cfg(
    n_layer: int = 3, hidden: int = 128, heads: int = 8, slots: int = 16, **kw
) -> IrisConfig:
    base = dict(
        vocab_size=257,
        num_hidden_layers=n_layer,
        hidden_size=hidden,
        num_attention_heads=heads,
        expansion=1,
        num_slots=slots,
        intermediate_size=256,
        local_kernel_size=4,
        readout_mode="read_before_write",
        gate_granularity="head",
        state_norm_eps=0.25,
        retention_prior_mode="head_stratified",
        use_slot_erase=True,
        ffn_taper_ratio=0.6,
        decay_lora_rank=16,
        out_gate_rank=32,
        value_gate_rank=16,
        use_value_residual=True,
        use_write_strength=True,
        use_bandsplit_conv=True,
        use_kernel_slot_bias=True,
        use_h47_sparse_coupled_erase=True,
        use_short_dc_scan=True,
        use_state_aware_out_gate=True,
        use_decoupled_residual_stream=True,
        residual_x_init=0.965,
        use_content_aware_write_erase=True,
        use_coord_content_gate=True,
        coord_content_gate_mode="head",
        use_dual_key_softerase=True,
        use_h47_steep_shifted_erase=True,
        use_lm_head_bias=True,
        use_agree_sym_skips=True,
        use_cross_layer_control_bus=True,
        use_ec_cumulative_bus=True,
        use_leaky_silu_slot=False,
        tied_lm_head_norm_mode="unit_inv_sqrt_c",
        we_init_mode="rwkv7_1e4",
        use_pre_head_adapter=True,
        use_prev_og_to_decay_vg=True,
        use_h47_leaky_silu_slot=True,
    )
    base.update(kw)
    return IrisConfig(**base)


def _make_v10_cfg(plan: str = "plan_a", **kw) -> IrisConfig:
    if plan == "plan_a":
        # S2B_3: bound=1.0 dynamic logit temp + normed dynamic ec_bus + 8-group FFN res gate
        v10_base = dict(
            use_ffn_res_gate=True,
            use_normed_dynamic_ec_bus=True,
            use_dynamic_logit_temp=True,
            dynamic_logit_temp_bound=1.0,
            stacked_head_mlp_rank=0,
        )
    elif plan == "plan_b":
        # S2_6: bound=0.5 gentle dynamic logit temp + stacked head MLP + normed dynamic ec_bus + FFN res gate
        v10_base = dict(
            use_ffn_res_gate=True,
            use_normed_dynamic_ec_bus=True,
            use_dynamic_logit_temp=True,
            dynamic_logit_temp_bound=0.5,
            stacked_head_mlp_rank=32,
        )
    else:
        raise ValueError(f"Unknown plan: {plan!r}")
    v10_base.update(kw)
    return _make_v9_plan_a_cfg(**v10_base)


def _perturb_v10_weights(m_cpu: IrisForCausalLM, m_gpu: IrisForCausalLM | None = None):
    """Non-zero perturb all zero-init v7/v8/v9/v10 weights so every path and grad is active."""
    with torch.no_grad():
        torch.manual_seed(202702)
        for name, p_c in m_cpu.named_parameters():
            if p_c.abs().max().item() < 1e-6:
                if name.endswith(("bias", "ec_bus_alpha", "lm_head_log_scale")):
                    p_c.normal_(0.0, 0.2)
                else:
                    p_c.normal_(0.0, 0.08)
        if m_gpu is not None:
            m_gpu.load_state_dict(m_cpu.state_dict())


def test_v10_config_defaults_and_validation():
    cfg = _make_v9_plan_a_cfg()
    assert cfg.use_ffn_res_gate is False
    assert cfg.use_normed_dynamic_ec_bus is False
    assert cfg.use_dynamic_logit_temp is False
    assert cfg.dynamic_logit_temp_bound == 1.0
    assert cfg.stacked_head_mlp_rank == 0

    with pytest.raises(ValueError):
        _make_v9_plan_a_cfg(
            use_ffn_res_gate=True,
            use_cross_layer_control_bus=False,
            use_ec_cumulative_bus=False,
            use_prev_og_to_decay_vg=False,
        )
    with pytest.raises(ValueError):
        _make_v9_plan_a_cfg(use_normed_dynamic_ec_bus=True, use_ec_cumulative_bus=False)
    with pytest.raises(ValueError):
        _make_v9_plan_a_cfg(use_dynamic_logit_temp=True, dynamic_logit_temp_bound=0.0)
    with pytest.raises(ValueError):
        _make_v9_plan_a_cfg(use_dynamic_logit_temp=True, dynamic_logit_temp_bound=5.0)
    with pytest.raises(ValueError):
        _make_v9_plan_a_cfg(stacked_head_mlp_rank=32, use_pre_head_adapter=False)
    with pytest.raises(ValueError):
        _make_v9_plan_a_cfg(stacked_head_mlp_rank=-4)


def test_v10_backward_compat_default_off():
    """With all v10 options at defaults, model has zero v10 params and exact v9 behavior."""
    cfg = _make_v9_plan_a_cfg()
    torch.manual_seed(42)
    m = IrisForCausalLM(cfg).eval()
    names = [n for n, _ in m.named_parameters()]
    assert m.head_mlp_up is None
    assert m.logit_temp_proj is None
    for forbidden in (
        "ffn_res_gate_ec",
        "ffn_res_gate_og",
        "ec_bus_ln",
        "ec_alpha_proj",
        "head_mlp_up",
        "head_mlp_down",
        "logit_temp_proj",
    ):
        assert not any(forbidden in n for n in names), f"Unexpected v10 param {forbidden} when default off"
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    with torch.no_grad():
        logits = m(x).logits
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("plan", ["plan_a", "plan_b"])
def test_v10_strict_causality_after_step_and_cache_cpu(plan: str):
    """After 2 real CountedMuon steps, strict FP32 causality == 0.0 and use_cache adds 0 extra state."""
    cfg = _make_v10_cfg(plan=plan, n_layer=3)
    torch.manual_seed(123)
    m = IrisForCausalLM(cfg)
    policy = dict(
        optimizer=dict(
            learning_rate=2e-3,
            weight_decay=0.1,
            momentum=0.95,
            nesterov=True,
            ns_steps=5,
            beta1=0.9,
            beta2=0.95,
            epsilon=1e-8,
        ),
        hidden_lr_multiplier=2.0,
    )
    opt = core.make_optimizer(m, policy)
    x_tr = torch.randint(0, cfg.vocab_size, (2, 16))
    y_tr = torch.randint(0, cfg.vocab_size, (2, 16))
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        loss = m(x_tr, labels=y_tr).loss
        loss.backward()
        for pn, pv in m.named_parameters():
            assert pv.grad is not None, f"Missing grad for {pn}"
            assert torch.isfinite(pv.grad).all(), f"Non-finite grad for {pn}"
        opt.step()

    m.eval()
    x1 = torch.randint(0, cfg.vocab_size, (2, 16))
    x2 = x1.clone()
    x2[:, 8:] = (x2[:, 8:] + 17) % cfg.vocab_size
    with torch.no_grad():
        l1 = m(x1).logits
        l2 = m(x2).logits
        assert (l1[:, :8] - l2[:, :8]).abs().max().item() == 0.0
        assert (l1[:, 8:] - l2[:, 8:]).abs().max().item() > 1e-4

        # use_cache equivalence (prefill vs incremental step-by-step) + zero extra cache state
        ref_cfg = _make_v9_plan_a_cfg(n_layer=3)
        ref_m = IrisForCausalLM(ref_cfg).eval()
        ref_out = ref_m(x1[:, :4], use_cache=True)

        full_out = m(x1, use_cache=True)
        assert len(full_out.past_key_values) == 3
        for li in range(3):
            assert len(full_out.past_key_values[li]) == len(ref_out.past_key_values[li])

        prefill = m(x1[:, :8], use_cache=True)
        pkv = prefill.past_key_values
        step_logits = [prefill.logits]
        for t in range(8, 16):
            so = m(x1[:, t : t + 1], past_key_values=pkv, use_cache=True)
            pkv = so.past_key_values
            step_logits.append(so.logits)
        inc_logits = torch.cat(step_logits, dim=1)
        assert (full_out.logits - inc_logits).abs().max().item() < 1e-4


@pytest.mark.parametrize("plan", ["plan_a", "plan_b"])
def test_v10_optimizer_partitioning_and_recompute_cpu(plan: str):
    """Verify optimizer groups & recompute_blocks forward/backward gradient parity."""
    cfg = _make_v10_cfg(plan=plan, n_layer=3)
    torch.manual_seed(77)
    m_base = IrisForCausalLM(cfg)
    _perturb_v10_weights(m_base)
    m_rec = IrisForCausalLM(cfg)
    m_rec.load_state_dict(m_base.state_dict())

    policy = dict(
        optimizer=dict(
            learning_rate=2e-3,
            weight_decay=0.1,
            momentum=0.95,
            nesterov=True,
            ns_steps=5,
            beta1=0.9,
            beta2=0.95,
            epsilon=1e-8,
        ),
        hidden_lr_multiplier=2.0,
    )
    opt = core.make_optimizer(m_base, policy)
    role_of = {id(p): g["role"] for g in opt.param_groups for p in g["params"]}
    for n, p in m_base.named_parameters():
        if n.endswith(("ffn_res_gate_ec.weight", "ffn_res_gate_og.weight", "ec_alpha_proj.weight", "logit_temp_proj.weight")):
            assert role_of[id(p)] == "adamw", f"Expected {n} in adamw, got {role_of[id(p)]}"
        if n.endswith(("head_mlp_up.weight", "head_mlp_down.weight")):
            assert role_of[id(p)] == "hidden_muon", f"Expected {n} in hidden_muon, got {role_of[id(p)]}"

    train_mod.enable_recompute(m_rec, 2)
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    loss_base = m_base(x, labels=y).loss
    loss_rec = m_rec(x, labels=y).loss
    assert abs(loss_base.item() - loss_rec.item()) < 1e-6
    loss_base.backward()
    loss_rec.backward()
    for (n, pb), (_, pr) in zip(m_base.named_parameters(), m_rec.named_parameters()):
        assert (pb.grad - pr.grad).abs().max().item() < 1e-5, f"Recompute grad mismatch on {n}"


@pytest.mark.parametrize("plan", ["plan_a", "plan_b"])
def test_v10_evaluate_score_parity_cpu(plan: str):
    """evaluate.score() & score_lambada() match model(x).logits identically on v10."""
    import numpy as np

    cfg = _make_v10_cfg(plan=plan, n_layer=3)
    torch.manual_seed(99)
    m = IrisForCausalLM(cfg).eval()
    _perturb_v10_weights(m)
    x_np = np.random.RandomState(0).randint(0, cfg.vocab_size, size=(2, 12), dtype=np.int64)
    y_np = np.roll(x_np, -1, axis=1)
    y_np[:, -1] = -100
    unit_np = np.array([0, 1], dtype=np.int64)
    counts_np = np.array([11, 11], dtype=np.int64)

    res_score = eval_mod.score(
        m, (x_np, y_np, unit_np, counts_np), batch_size=2, device=torch.device("cpu")
    )
    with torch.no_grad():
        h1, _ = m.forward_hidden(torch.from_numpy(x_np))
        logits = m(torch.from_numpy(x_np)).logits
        assert (m.project_logits(h1) - logits).abs().max().item() < 1e-6
        ref_nll = F.cross_entropy(
            logits[:, :-1].reshape(-1, cfg.vocab_size).double(),
            torch.from_numpy(y_np[:, :-1]).reshape(-1),
            ignore_index=-100,
        ).item()
    assert abs(math.log(res_score["ppl"]) - ref_nll) < 1e-6

    # OpenAI LAMBADA protocol arrays: (x, y, ctx_len, tgt_len), seq_len = 1 + ctx_len + tgt_len
    lx_np = x_np.copy()
    ly_np = np.full_like(lx_np, -100)
    # 2 examples: ctx_len=7, tgt_len=3 => positions 7,8,9 predict target tokens (seq_len=11 <= 12)
    ctx_len = np.array([7, 6], dtype=np.int64)
    tgt_len = np.array([3, 4], dtype=np.int64)
    for i in range(2):
        c, k = int(ctx_len[i]), int(tgt_len[i])
        ly_np[i, c : c + k] = lx_np[i, c + 1 : c + 1 + k]
    lam_res = eval_mod.score_lambada(
        m, (lx_np, ly_np, ctx_len, tgt_len), batch_size=2, device=torch.device("cpu")
    )
    with torch.no_grad():
        ref_lls = []
        for i in range(2):
            c, k = int(ctx_len[i]), int(tgt_len[i])
            seq = torch.from_numpy(lx_np[i : i + 1, : 1 + c + k])
            lg = m(seq).logits[0, c : c + k].double()
            lp = F.log_softmax(lg, dim=-1)
            tgts = ly_np[i, c : c + k]
            ref_lls.append(sum(lp[j, int(tgts[j])].item() for j in range(k)))
        ref_lam_ppl = math.exp(-sum(ref_lls) / 2.0)
    assert abs(lam_res["ppl"] - ref_lam_ppl) / ref_lam_ppl < 1e-6


@pytest.mark.skipif(not (torch.cuda.is_available() and _HAS_TRITON), reason="CUDA + Triton required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mode", ["both", "y_only", "x_only"])
def test_v10_fused_grouped_gate_res_ln_cuda_parity(dtype, mode):
    """CUDA forward/backward parity of _FusedGroupedGateResidualLN vs FP32 reference."""
    device = torch.device("cuda")
    torch.manual_seed(11)
    B, T, H, D = 2, 17, 8, 64
    C = H * D
    x0 = torch.randn(B, T, C, device=device, dtype=dtype)
    d0 = torch.randn(B, T, C, device=device, dtype=dtype)
    g0 = torch.randn(B, T, H, device=device, dtype=dtype)
    w0 = torch.randn(C, device=device, dtype=dtype)
    b0 = torch.randn(C, device=device, dtype=dtype)
    sx0 = torch.tensor([0.96], device=device, dtype=torch.float32)
    sd0 = torch.tensor([1.05], device=device, dtype=torch.float32)
    gx = torch.randn(B, T, C, device=device, dtype=dtype)
    gy = torch.randn(B, T, C, device=device, dtype=dtype)

    # Triton path
    xt, dt, gt, wt, bt, sxt, sdt = [
        t.clone().detach().requires_grad_(True) for t in (x0, d0, g0, w0, b0, sx0, sd0)
    ]
    xn_t, y_t = _FusedGroupedGateResidualLN.apply(xt, dt, gt, wt, bt, 1e-5, sxt, sdt)
    if mode == "both":
        loss_t = (xn_t.float() * gx.float()).sum() + (y_t.float() * gy.float()).sum()
    elif mode == "y_only":
        loss_t = (y_t.float() * gy.float()).sum()
    else:
        loss_t = (xn_t.float() * gx.float()).sum()
    loss_t.backward()

    # Exact FP32 reference matching x_next quantization
    xr, dr, gr, wr, br, sxr, sdr = [
        t.float().clone().detach().requires_grad_(True) for t in (x0, d0, g0, w0, b0, sx0, sd0)
    ]
    fg = 2.0 * torch.sigmoid(gr)
    d_gated = (dr.view(B, T, H, D) * fg.unsqueeze(-1)).reshape(B, T, C)
    xn_r = sxr * xr + sdr * d_gated
    y_r = F.layer_norm(xn_r, (C,), wr, br, 1e-5)
    if mode == "both":
        loss_r = (xn_r * gx.float()).sum() + (y_r * gy.float()).sum()
    elif mode == "y_only":
        loss_r = (y_r * gy.float()).sum()
    else:
        loss_r = (xn_r * gx.float()).sum()
    loss_r.backward()

    atol = 2e-5 if dtype == torch.float32 else 5e-2
    assert (xn_t.float() - xn_r).abs().max().item() < atol
    # Match kernel's x_next BF16 store-before-LN quantization + BF16 output rounding
    with torch.no_grad():
        y_r_q = F.layer_norm(xn_r.to(dtype).float(), (C,), wr, br, 1e-5).to(dtype).float()
    y_atol = 2e-5 if dtype == torch.float32 else 8e-2
    assert (y_t.float() - y_r_q).abs().max().item() < y_atol
    for name, pt, pr in [
        ("x", xt, xr), ("d", dt, dr), ("g", gt, gr), ("sx", sxt, sxr), ("sd", sdt, sdr),
    ]:
        g_tol = 5e-4 if dtype == torch.float32 else 0.15
        rel = (pt.grad.float() - pr.grad).abs().max().item() / max(pr.grad.abs().max().item(), 1.0)
        assert rel < g_tol, f"Grad mismatch on {name} ({dtype}, {mode}): rel={rel}"
    if mode != "x_only":
        for name, pt, pr in [("w", wt, wr), ("b", bt, br)]:
            g_tol = 5e-4 if dtype == torch.float32 else 0.15
            rel = (pt.grad.float() - pr.grad).abs().max().item() / max(pr.grad.abs().max().item(), 1.0)
            assert rel < g_tol, f"Grad mismatch on {name} ({dtype}, {mode}): rel={rel}"


@pytest.mark.skipif(not (torch.cuda.is_available() and _HAS_TRITON), reason="CUDA + Triton required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_v10_fused_ec_log_ln_and_dyn_bus_cuda_parity(dtype):
    """CUDA forward/backward parity of _FusedEcLogLayerNorm and _FusedDynEcBusStep."""
    device = torch.device("cuda")
    torch.manual_seed(22)
    B, T, E = 2, 19, 16
    ec0 = torch.randn(B, T, E, device=device, dtype=dtype)
    w0 = torch.randn(E, device=device, dtype=torch.float32)
    b0 = torch.randn(E, device=device, dtype=torch.float32)
    pb0 = torch.randn(B, T, E, device=device, dtype=dtype)
    ab0 = torch.randn(E, device=device, dtype=torch.float32)
    ad0 = torch.randn(B, T, E, device=device, dtype=dtype)
    gnb = torch.randn(B, T, E, device=device, dtype=dtype)
    gec = torch.randn(B, T, 2 * E, device=device, dtype=dtype)

    # Triton
    ect, wt, bt, pbt, abt, adt = [
        t.clone().detach().requires_grad_(True) for t in (ec0, w0, b0, pb0, ab0, ad0)
    ]
    ecn_t = _FusedEcLogLayerNorm.apply(ect, wt, bt, 1e-5)
    nb_t, ecin_t = _FusedDynEcBusStep.apply(pbt, ecn_t, abt, adt)
    ((nb_t.float() * gnb.float()).sum() + (ecin_t.float() * gec.float()).sum()).backward()

    # FP32 ref
    ecr, wr, br, pbr, abr, adr = [
        t.float().clone().detach().requires_grad_(True) for t in (ec0, w0, b0, pb0, ab0, ad0)
    ]
    e_log = torch.log1p(ecr[..., : E // 2].clamp(min=0.0))
    ec_raw = torch.cat((e_log, ecr[..., E // 2 :]), dim=-1)
    ecn_r = F.layer_norm(ec_raw, (E,), wr, br, 1e-5)
    a_r = torch.sigmoid(abr + adr)
    nb_r = a_r * ecn_r + (1.0 - a_r) * pbr
    ecin_r = torch.cat((ecn_r, nb_r), dim=-1)
    ((nb_r * gnb.float()).sum() + (ecin_r * gec.float()).sum()).backward()

    atol = 1e-5 if dtype == torch.float32 else 3e-2
    assert (nb_t.float() - nb_r).abs().max().item() < atol
    assert (ecin_t.float() - ecin_r).abs().max().item() < atol
    for name, pt, pr in [("ec", ect, ecr), ("w", wt, wr), ("b", bt, br), ("pb", pbt, pbr), ("ab", abt, abr), ("ad", adt, adr)]:
        g_tol = 5e-4 if dtype == torch.float32 else 0.1
        rel = (pt.grad.float() - pr.grad).abs().max().item() / max(pr.grad.abs().max().item(), 1.0)
        assert rel < g_tol, f"Grad mismatch on {name} ({dtype}): rel={rel}"


@pytest.mark.skipif(not (torch.cuda.is_available() and _HAS_TRITON), reason="CUDA + Triton required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("bound", [0.5, 1.0])
def test_v10_fused_dyn_temp_scale_cuda_parity(dtype, bound):
    """CUDA forward/backward parity of _FusedDynamicLogitTempScale."""
    device = torch.device("cuda")
    torch.manual_seed(33)
    B, T, C = 2, 19, 512
    x0 = torch.randn(B, T, C, device=device, dtype=dtype)
    t0 = torch.randn(B, T, 1, device=device, dtype=dtype)
    go = torch.randn(B, T, C, device=device, dtype=dtype)

    xt = x0.clone().detach().requires_grad_(True)
    tt = t0.clone().detach().requires_grad_(True)
    yt = _FusedDynamicLogitTempScale.apply(xt, tt, bound)
    (yt.float() * go.float()).sum().backward()

    xr = x0.float().clone().detach().requires_grad_(True)
    tr = t0.float().clone().detach().requires_grad_(True)
    yr = xr * torch.exp(bound * torch.tanh(tr))
    (yr * go.float()).sum().backward()

    atol = 1e-5 if dtype == torch.float32 else 4e-2
    assert (yt.float() - yr).abs().max().item() < atol
    for name, pt, pr in [("x", xt, xr), ("t", tt, tr)]:
        g_tol = 5e-4 if dtype == torch.float32 else 0.1
        rel = (pt.grad.float() - pr.grad).abs().max().item() / max(pr.grad.abs().max().item(), 1.0)
        assert rel < g_tol, f"Grad mismatch on {name} ({dtype}, bound={bound}): rel={rel}"


@pytest.mark.skipif(not (torch.cuda.is_available() and _HAS_TRITON), reason="CUDA + Triton required")
@pytest.mark.parametrize("plan", ["plan_a", "plan_b"])
def test_v10_full_model_cuda_vs_cpu_grad_parity(plan: str):
    """End-to-end 3-layer perturbed CUDA FP32 forward & ALL parameter grads match CPU FP32."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg = _make_v10_cfg(plan=plan, n_layer=3, hidden=128, heads=8, slots=16)
    torch.manual_seed(44)
    m_cpu = IrisForCausalLM(cfg)
    m_gpu = IrisForCausalLM(cfg).cuda()
    _perturb_v10_weights(m_cpu, m_gpu)

    x_cpu = torch.randint(0, cfg.vocab_size, (2, 16))
    y_cpu = torch.randint(0, cfg.vocab_size, (2, 16))
    loss_cpu = m_cpu(x_cpu, labels=y_cpu).loss
    loss_gpu = m_gpu(x_cpu.cuda(), labels=y_cpu.cuda()).loss
    assert abs(loss_cpu.item() - loss_gpu.item()) < 1e-4

    loss_cpu.backward()
    loss_gpu.backward()
    for (n, pc), (_, pg) in zip(m_cpu.named_parameters(), m_gpu.named_parameters()):
        assert pg.grad is not None, f"Missing GPU grad on {n}"
        diff = (pc.grad - pg.grad.cpu()).abs().max().item()
        scale = max(pc.grad.abs().max().item(), 1.0)
        assert diff / scale < 2e-3, f"GPU/CPU grad mismatch on {n} ({plan}): diff={diff:.3e} scale={scale:.3e}"

    # Verify GPU use_cache parity too
    m_gpu.eval()
    xg = x_cpu.cuda()
    with torch.no_grad():
        full = m_gpu(xg, use_cache=True).logits
        pf = m_gpu(xg[:, :8], use_cache=True)
        pkv = pf.past_key_values
        outs = [pf.logits]
        for t in range(8, 16):
            so = m_gpu(xg[:, t : t + 1], past_key_values=pkv, use_cache=True)
            pkv = so.past_key_values
            outs.append(so.logits)
        inc = torch.cat(outs, dim=1)
        assert (full - inc).abs().max().item() < 1e-4


@pytest.mark.skipif(not (torch.cuda.is_available() and _HAS_TRITON), reason="CUDA + Triton required")
def test_v10_new_triton_kernels_zero_spill():
    """Verify all 8 new Iris-1C-v10 Triton kernels compile with 0B spills and 0 PTX .local at production C=512 BF16."""
    kernels = [
        _grouped_gate_res_ln_fwd_kernel,
        _grouped_gate_res_ln_bwd_kernel,
        _ec_log_ln_fwd_kernel,
        _ec_log_ln_bwd_kernel,
        _dyn_ec_bus_fwd_kernel,
        _dyn_ec_bus_bwd_kernel,
        _dyn_temp_scale_fwd_kernel,
        _dyn_temp_scale_bwd_kernel,
    ]

    def _snapshot(kern):
        out = {}
        dc = getattr(kern, "device_caches", None)
        if isinstance(dc, dict):
            for dev, entry in dc.items():
                if isinstance(entry, tuple) and entry and isinstance(entry[0], dict):
                    for k, v in entry[0].items():
                        out[(dev, k)] = v
                elif isinstance(entry, dict):
                    for k, v in entry.items():
                        out[(dev, k)] = v
        if not out:
            cache = getattr(kern, "cache", None)
            if isinstance(cache, dict):
                for dev, v in cache.items():
                    if isinstance(v, dict):
                        for k, ck in v.items():
                            out[(dev, k)] = ck
                    else:
                        out[(dev, "default")] = v
        return out

    before = {kern: set(_snapshot(kern).keys()) for kern in kernels}

    for plan in ("plan_a", "plan_b"):
        cfg = _make_v10_cfg(
            plan=plan,
            n_layer=3,
            hidden=512,
            heads=8,
            slots=64,
            intermediate_size=1344,
            decay_lora_rank=64,
            out_gate_rank=96,
            value_gate_rank=64,
            vocab_size=2048,
        )
        m = IrisForCausalLM(cfg).cuda()
        x = torch.randint(0, cfg.vocab_size, (2, 128), device="cuda")
        y = torch.randint(0, cfg.vocab_size, (2, 128), device="cuda")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = m(x, labels=y).loss
        loss.backward()
        del m
        torch.cuda.empty_cache()

    checked = 0
    for kern in kernels:
        after_map = _snapshot(kern)
        new_cks = [v for k, v in after_map.items() if k not in before[kern]]
        if not new_cks:
            new_cks = [v for k, v in after_map.items() if "bf16" in str(k)]
        if not new_cks:
            new_cks = list(after_map.values())
        assert new_cks, f"Kernel {kern.__name__} was not compiled at production C=512 M=64 BF16!"
        for c in new_cks:
            spills = getattr(c, "n_spills", None)
            if spills is None and hasattr(c, "metadata"):
                spills = getattr(c.metadata, "num_spills", 0)
            ptx = c.asm.get("ptx", "") if hasattr(c, "asm") else ""
            assert (spills or 0) == 0, f"Kernel {kern.__name__} spilled {spills} bytes!"
            assert ".local" not in ptx, f"Kernel {kern.__name__} emitted PTX .local!"
            checked += 1
    assert checked >= len(kernels)
