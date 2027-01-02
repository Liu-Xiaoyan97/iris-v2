"""Comprehensive unit, parity, causality, cache, recompute, optimizer, floor & zero-spill Triton tests for Iris-1C-v11."""
from __future__ import annotations

import math
import pytest
import torch
from torch.nn import functional as F

import evaluate as eval_mod
import train as train_mod
from models import IrisConfig, IrisForCausalLM
from models.modeling_iris import (
    _FusedDualAnchorBlend,
    _HAS_TRITON,
    _fused_dual_anchor_blend,
)
from models.utils.causalKernelMixer import (
    _FusedReadWriteDecayPrepBand,
)

if _HAS_TRITON:
    from models.modeling_iris import (
        _dual_anchor_blend_bwd_kernel,
        _dual_anchor_blend_fwd_kernel,
    )
    from models.utils.causalKernelMixer import (
        _read_write_decay_prep_band_fwd_kernel,
        _write_decay_prep_band_bwd_kernel,
    )
from training import core


def _make_v10_plan_a_cfg(
    n_layer: int = 4, hidden: int = 128, heads: int = 8, slots: int = 16, **kw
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
        use_ffn_res_gate=True,
        use_normed_dynamic_ec_bus=True,
        use_dynamic_logit_temp=True,
        dynamic_logit_temp_bound=1.0,
        stacked_head_mlp_rank=0,
    )
    base.update(kw)
    return IrisConfig(**base)


def _make_v11_cfg(plan: str = "plan_a", **kw) -> IrisConfig:
    if plan == "plan_a":
        # S2_6: dual-anchor value residual + B47 Anti-Jensen H4-H7 bounded decay
        v11_base = dict(
            use_dual_anchor_value_residual=True,
            use_h47_antijensen_decay=True,
        )
    elif plan == "plan_b":
        # S2_1: dual-anchor value residual only (clean 34L ablation control)
        v11_base = dict(
            use_dual_anchor_value_residual=True,
            use_h47_antijensen_decay=False,
        )
    else:
        raise ValueError(f"Unknown plan: {plan!r}")
    v11_base.update(kw)
    return _make_v10_plan_a_cfg(**v11_base)


def _perturb_v11_weights(m_cpu: IrisForCausalLM, m_gpu: IrisForCausalLM | None = None):
    """Non-zero perturb all zero-init v7..v11 weights so every path and gradient is active."""
    with torch.no_grad():
        torch.manual_seed(202711)
        for name, p_c in m_cpu.named_parameters():
            if p_c.abs().max().item() < 1e-6:
                if name.endswith(("bias", "ec_bus_alpha", "lm_head_log_scale")):
                    p_c.normal_(0.0, 0.2)
                else:
                    p_c.normal_(0.0, 0.08)
        if m_gpu is not None:
            m_gpu.load_state_dict(m_cpu.state_dict())


def test_v11_config_defaults_and_validation():
    cfg = _make_v10_plan_a_cfg()
    assert cfg.use_dual_anchor_value_residual is False
    assert cfg.use_h47_antijensen_decay is False

    with pytest.raises(ValueError):
        _make_v10_plan_a_cfg(use_dual_anchor_value_residual="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        _make_v10_plan_a_cfg(use_h47_antijensen_decay=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        _make_v10_plan_a_cfg(
            use_dual_anchor_value_residual=True,
            use_value_residual=False,
            use_cross_layer_control_bus=False,
            use_ec_cumulative_bus=False,
            use_normed_dynamic_ec_bus=False,
            use_ffn_res_gate=False,
            use_prev_og_to_decay_vg=False,
        )
    with pytest.raises(ValueError):
        _make_v10_plan_a_cfg(use_h47_antijensen_decay=True, retention_prior_mode="uniform")
    with pytest.raises(ValueError):
        _make_v10_plan_a_cfg(use_h47_antijensen_decay=True, use_retention_prior=False)


def test_v11_backward_compat_default_off():
    """With all v11 options at defaults, model has zero v11 params/buffers and exact v10 structure."""
    cfg = _make_v10_plan_a_cfg()
    torch.manual_seed(42)
    m = IrisForCausalLM(cfg).eval()
    names = [n for n, _ in m.named_parameters()]
    buf_names = [n for n, _ in m.named_buffers()]
    assert not any("vprev_gate" in n for n in names)
    assert not any("h47_prior_floor" in n for n in buf_names)
    for blk in m.block:
        assert blk.vprev_gate is None
        assert blk.mixer.h47_prior_floor is None


def test_v11_plan_a_and_b_structure_and_indestructible_floor():
    m_a = IrisForCausalLM(_make_v11_cfg("plan_a")).eval()
    m_b = IrisForCausalLM(_make_v11_cfg("plan_b")).eval()
    for m in (m_a, m_b):
        assert m.block[0].vprev_gate is None
        assert m.block[1].vprev_gate is None
        assert m.block[2].vprev_gate is not None
        assert m.block[3].vprev_gate is not None
        assert m.block[2].vprev_gate.weight.abs().max().item() == 0.0
    assert m_a.block[0].mixer.h47_prior_floor is not None
    assert m_a.block[0].mixer.h47_prior_floor.shape == (1, 1, 4, 16)
    assert m_b.block[0].mixer.h47_prior_floor is None

    # Indestructible floor invariant: even if retention_prior is pushed down by -15.0,
    # H4..H7 effective decay cannot collapse below 1 - 2 * sigmoid(-floor).
    mx = m_a.block[0].mixer
    floor = mx.h47_prior_floor.clone()
    with torch.no_grad():
        mx.retention_prior[:, :, 4:, :] -= 15.0
        # Verify H7 slowest slot floor corresponds to tau = 10000 -> forget <= 2e-4 -> td >= 0.9998
        max_forget_h7 = 2.0 * torch.sigmoid(-floor[0, 0, -1, -1]).item()
        assert max_forget_h7 < 2.5e-4
        # Run actual CPU forward of _fused_read_write_decay_h47_coupled_prep with extreme negative d=-10
        from models.utils.causalKernelMixer import _fused_read_write_decay_h47_coupled_prep

        B, T, H, M = 1, 4, 8, 16
        rg = torch.randn(B, T, H, M)
        wg = torch.randn(B, T, H, M)
        d_ext = torch.full((B, T, H, M), -10.0)
        beta = torch.zeros(B, T, H)
        _, _, td = _fused_read_write_decay_h47_coupled_prep(
            rg, wg, d_ext, mx.retention_prior, beta, None, mx.replenish_scale_h47,
            zero_erase=True, use_h47_antijensen_decay=True, h47_prior_floor=floor,
        )
        expected_min = 1.0 - 2.0 * torch.sigmoid(-floor)
        assert (td[:, :, 4:, :] >= expected_min - 1e-6).all()
        assert td[:, :, 7, -1].min().item() > 0.9997


@pytest.mark.skipif(not (torch.cuda.is_available() and _HAS_TRITON), reason="CUDA+Triton required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_v11_dual_anchor_blend_kernel_parity(dtype):
    torch.manual_seed(2027)
    B, T, H, D = 2, 33, 8, 64
    v0_ref = torch.randn(B, T, H, D, device="cuda", dtype=dtype).requires_grad_(True)
    vp_ref = torch.randn(B, T, H, D, device="cuda", dtype=dtype).requires_grad_(True)
    g_ref = torch.randn(B, T, H, device="cuda", dtype=dtype).requires_grad_(True)
    grad_out = torch.randn(B, T, H, D, device="cuda", dtype=dtype)

    v0_tri = v0_ref.detach().clone().requires_grad_(True)
    vp_tri = vp_ref.detach().clone().requires_grad_(True)
    g_tri = g_ref.detach().clone().requires_grad_(True)

    out_ref = (v0_ref.float() + torch.tanh(g_ref.float()).unsqueeze(-1) * (vp_ref.float() - v0_ref.float())).to(dtype)
    out_ref.backward(grad_out)

    out_tri = _fused_dual_anchor_blend(v0_tri, vp_tri, g_tri)
    out_tri.backward(grad_out)

    tol_f = 1e-5 if dtype == torch.float32 else (2e-2 if dtype == torch.bfloat16 else 5e-3)
    tol_g = 2e-5 if dtype == torch.float32 else (5e-2 if dtype == torch.bfloat16 else 1e-2)
    assert (out_ref.float() - out_tri.float()).abs().max().item() < tol_f
    assert (v0_ref.grad.float() - v0_tri.grad.float()).abs().max().item() < tol_g
    assert (vp_ref.grad.float() - vp_tri.grad.float()).abs().max().item() < tol_g
    assert (g_ref.grad.float() - g_tri.grad.float()).abs().max().item() < tol_g


@pytest.mark.skipif(not (torch.cuda.is_available() and _HAS_TRITON), reason="CUDA+Triton required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("zero_erase", [False, True])
@pytest.mark.parametrize("prior_case", ["equal", "above", "below"])
def test_v11_antijensen_band_prep_kernel_parity(dtype, zero_erase, prior_case):
    """Exact forward & backward parity of fused Anti-Jensen H4-H7 decay prep vs PyTorch FP32 ref."""
    torch.manual_seed(1234)
    B, T, H, M = 2, 17, 8, 64
    half_h = H // 2
    half_gate = half_h * M
    decay_r = 32
    stride_rg0 = half_gate + 8
    off_beta = half_gate + decay_r
    off_erase = 0 if zero_erase else off_beta + half_h
    stride_wp = off_beta + half_h + (0 if zero_erase else half_h) + 4
    be_stride = H if zero_erase else 2 * H

    rg0 = torch.randn(B, T, stride_rg0, device="cuda", dtype=dtype)
    rg1 = torch.randn(B, T, half_gate, device="cuda", dtype=dtype)
    wp = torch.randn(2, B, T, stride_wp, device="cuda", dtype=dtype)
    be_u = torch.randn(B, T, be_stride, device="cuda", dtype=dtype)
    td_band = torch.randn(2, B, T, half_gate, device="cuda", dtype=dtype) * 2.0

    floor = torch.empty((1, 1, half_h, M), device="cuda", dtype=torch.float32)
    for hi, (lo, hi_t) in enumerate([(250.0, 750.0), (600.0, 1800.0), (1500.0, 4500.0), (3500.0, 10000.0)]):
        taus = torch.exp(torch.linspace(math.log(lo), math.log(hi_t), M, dtype=torch.float64, device="cuda"))
        floor[0, 0, hi] = torch.logit(torch.exp(-1.0 / taus)).float()

    prior = torch.randn(1, 1, H, M, device="cuda", dtype=torch.float32)
    if prior_case == "equal":
        prior[:, :, half_h:, :] = floor.clone()
    elif prior_case == "above":
        prior[:, :, half_h:, :] = floor + 0.5
    else:
        prior[:, :, half_h:, :] = floor - 0.5

    b_beta = torch.randn(H, device="cuda", dtype=torch.float32) * 0.2
    b_erase = None if zero_erase else (torch.randn(H, device="cuda", dtype=torch.float32) * 0.2)
    rep_s = None if zero_erase else (torch.randn(1, 1, half_h, 1, device="cuda", dtype=torch.float32) * 0.2)
    rb = torch.randn(1, 1, H, M, device="cuda", dtype=torch.float32) * 0.1
    wb = torch.randn(1, 1, H, M, device="cuda", dtype=torch.float32) * 0.1

    # Triton tensors
    t_rg0 = rg0.clone().requires_grad_(True)
    t_rg1 = rg1.clone().requires_grad_(True)
    t_wp = wp.clone().requires_grad_(True)
    t_td = td_band.clone().requires_grad_(True)
    t_prior = prior.clone().requires_grad_(True)
    t_bb = b_beta.clone().requires_grad_(True)
    t_be = None if zero_erase else b_erase.clone().requires_grad_(True)
    t_rep = None if zero_erase else rep_s.clone().requires_grad_(True)
    t_rb = rb.clone().requires_grad_(True)
    t_wb = wb.clone().requires_grad_(True)
    t_beu = be_u.clone().requires_grad_(True)

    rw_t, wg_t, td_t, adc_t, bdc_t = _FusedReadWriteDecayPrepBand.apply(
        t_rg0, t_rg1, t_wp, t_td, t_prior, t_bb, t_be, t_rep, t_rb, t_wb,
        H, M, off_beta, off_erase, (not zero_erase), True, t_beu,
        True, (not zero_erase), zero_erase, True, False, True, True, floor,
    )

    # Pure PyTorch FP32 reference
    r_rg0 = rg0.clone().requires_grad_(True)
    r_rg1 = rg1.clone().requires_grad_(True)
    r_wp = wp.clone().requires_grad_(True)
    r_td = td_band.clone().requires_grad_(True)
    r_prior = prior.clone().requires_grad_(True)
    r_bb = b_beta.clone().requires_grad_(True)
    r_be = None if zero_erase else b_erase.clone().requires_grad_(True)
    r_rep = None if zero_erase else rep_s.clone().requires_grad_(True)
    r_rb = rb.clone().requires_grad_(True)
    r_wb = wb.clone().requires_grad_(True)
    r_beu = be_u.clone().requires_grad_(True)

    read_logits = torch.cat(
        (r_rg0[..., :half_gate].reshape(B, T, half_h, M), r_rg1.reshape(B, T, half_h, M)), dim=2
    )
    write_logits = torch.cat(
        (r_wp[0, ..., :half_gate].reshape(B, T, half_h, M), r_wp[1, ..., :half_gate].reshape(B, T, half_h, M)), dim=2
    )
    decay_logits = torch.cat(
        (r_td[0].reshape(B, T, half_h, M), r_td[1].reshape(B, T, half_h, M)), dim=2
    )
    beta_key = torch.cat(
        (r_wp[0, ..., off_beta : off_beta + half_h], r_wp[1, ..., off_beta : off_beta + half_h]), dim=-1
    )
    beta_logits = r_beu[..., :H].float() + beta_key.float() + r_bb.float().view(1, 1, H)
    if zero_erase:
        erase_logits = None
    else:
        erase_key = torch.cat(
            (r_wp[0, ..., off_erase : off_erase + half_h], r_wp[1, ..., off_erase : off_erase + half_h]), dim=-1
        )
        erase_logits = r_beu[..., H : 2 * H].float() + erase_key.float() + r_be.float().view(1, 1, H)

    from models.utils.causalKernelMixer import _fused_read_write_decay_h47_coupled_prep

    rw_r, wg_r, td_r = _fused_read_write_decay_h47_coupled_prep(
        read_logits, write_logits, decay_logits, r_prior, beta_logits, erase_logits, r_rep,
        r_bias=r_rb, w_bias=r_wb, use_softerase=(not zero_erase), zero_erase=zero_erase,
        use_h47_steep_shifted=True, use_leaky_silu_slot=False, use_h47_leaky_silu_slot=True,
        use_h47_antijensen_decay=True, h47_prior_floor=floor,
    )
    adc_r = td_r[:, :, :half_h].mean(dim=-1)
    bdc_r = torch.sigmoid(beta_logits[:, :, :half_h])

    assert (rw_t - rw_r).abs().max().item() < 1e-5
    assert (wg_t - wg_r).abs().max().item() < 1e-5
    assert (td_t - td_r).abs().max().item() < 1e-5
    assert (adc_t - adc_r).abs().max().item() < 1e-5
    assert (bdc_t - bdc_r).abs().max().item() < 1e-5

    g_rw = torch.randn_like(rw_t)
    g_wg = torch.randn_like(wg_t)
    g_td = torch.randn_like(td_t)
    g_adc = torch.randn_like(adc_t)
    g_bdc = torch.randn_like(bdc_t)

    (rw_t * g_rw).sum().add((wg_t * g_wg).sum()).add((td_t * g_td).sum()).add((adc_t * g_adc).sum()).add((bdc_t * g_bdc).sum()).backward()
    (rw_r * g_rw).sum().add((wg_r * g_wg).sum()).add((td_r * g_td).sum()).add((adc_r * g_adc).sum()).add((bdc_r * g_bdc).sum()).backward()

    tol = 5e-4 if dtype == torch.float32 else 2e-2
    pairs = [
        ("rg0_active", t_rg0.grad[..., :half_gate], r_rg0.grad[..., :half_gate]),
        ("rg1", t_rg1.grad, r_rg1.grad),
        ("wp_wg", t_wp.grad[..., :half_gate], r_wp.grad[..., :half_gate]),
        ("wp_beta", t_wp.grad[..., off_beta : off_beta + half_h], r_wp.grad[..., off_beta : off_beta + half_h]),
        ("td", t_td.grad, r_td.grad),
        ("prior", t_prior.grad, r_prior.grad),
        ("b_beta", t_bb.grad, r_bb.grad),
        ("rb", t_rb.grad, r_rb.grad),
        ("wb", t_wb.grad, r_wb.grad),
        ("be_u", t_beu.grad, r_beu.grad),
    ]
    if not zero_erase:
        pairs.append(
            ("wp_erase", t_wp.grad[..., off_erase : off_erase + half_h], r_wp.grad[..., off_erase : off_erase + half_h])
        )
    for label, gt, gr in pairs:
        err = (gt.float() - gr.float()).abs().max().item()
        assert err < tol, f"{label} grad mismatch ({dtype}, zero_erase={zero_erase}, {prior_case}): {err}"
    if not zero_erase:
        assert (t_be.grad.float() - r_be.grad.float()).abs().max().item() < tol
        assert (t_rep.grad.float() - r_rep.grad.float()).abs().max().item() < tol


@pytest.mark.skipif(not (torch.cuda.is_available() and _HAS_TRITON), reason="CUDA+Triton required")
@pytest.mark.parametrize("zero_erase", [False, True])
def test_v11_antijensen_fp32_one_boundary_parity(zero_erase):
    """Regression test for FP32 a_unclamped == 1.0 boundary (d=+10 on tau=10000 H7)."""
    torch.manual_seed(202703)
    B, T, H, M = 2, 16, 8, 64
    half_h = H // 2
    half_gate = half_h * M
    decay_r = 32
    stride_rg0 = half_gate + 8
    off_beta = half_gate + decay_r
    off_erase = 0 if zero_erase else off_beta + half_h
    stride_wp = off_beta + half_h + (0 if zero_erase else half_h) + 4
    be_stride = H if zero_erase else 2 * H

    rg0 = torch.randn(B, T, stride_rg0, device="cuda", dtype=torch.float32)
    rg1 = torch.randn(B, T, half_gate, device="cuda", dtype=torch.float32)
    wp = torch.randn(2, B, T, stride_wp, device="cuda", dtype=torch.float32)
    be_u = torch.randn(B, T, be_stride, device="cuda", dtype=torch.float32)
    # Force large positive d=+10.0 so td_base_hi rounds to exact 1.0 in FP32 on H7 slow slots
    td_band = torch.full((2, B, T, half_gate), 10.0, device="cuda", dtype=torch.float32)

    floor = torch.empty((1, 1, half_h, M), device="cuda", dtype=torch.float32)
    for hi, (lo, hi_t) in enumerate([(250.0, 750.0), (600.0, 1800.0), (1500.0, 4500.0), (3500.0, 10000.0)]):
        taus = torch.exp(torch.linspace(math.log(lo), math.log(hi_t), M, dtype=torch.float64, device="cuda"))
        floor[0, 0, hi] = torch.logit(torch.exp(-1.0 / taus)).float()
    prior = torch.randn(1, 1, H, M, device="cuda", dtype=torch.float32)
    prior[:, :, half_h:, :] = floor + 0.5

    b_beta = torch.zeros(H, device="cuda", dtype=torch.float32)
    b_erase = None if zero_erase else torch.zeros(H, device="cuda", dtype=torch.float32)
    rep_s = None if zero_erase else torch.zeros(1, 1, half_h, 1, device="cuda", dtype=torch.float32)

    t_wp = wp.clone().requires_grad_(True)
    t_td = td_band.clone().requires_grad_(True)
    t_prior = prior.clone().requires_grad_(True)
    t_beu = be_u.clone().requires_grad_(True)
    _, _, td_t, _, _ = _FusedReadWriteDecayPrepBand.apply(
        rg0, rg1, t_wp, t_td, t_prior, b_beta, b_erase, rep_s, None, None,
        H, M, off_beta, off_erase, (not zero_erase), True, t_beu,
        True, (not zero_erase), zero_erase, True, False, True, True, floor,
    )
    assert (td_t[:, :, 7, -1] == 1.0).any(), "Test must hit FP32 exact 1.0 boundary"

    r_wp = wp.clone().requires_grad_(True)
    r_td = td_band.clone().requires_grad_(True)
    r_prior = prior.clone().requires_grad_(True)
    r_beu = be_u.clone().requires_grad_(True)
    read_logits = torch.cat((rg0[..., :half_gate].reshape(B, T, half_h, M), rg1.reshape(B, T, half_h, M)), dim=2)
    write_logits = torch.cat((r_wp[0, ..., :half_gate].reshape(B, T, half_h, M), r_wp[1, ..., :half_gate].reshape(B, T, half_h, M)), dim=2)
    decay_logits = torch.cat((r_td[0].reshape(B, T, half_h, M), r_td[1].reshape(B, T, half_h, M)), dim=2)
    beta_key = torch.cat((r_wp[0, ..., off_beta : off_beta + half_h], r_wp[1, ..., off_beta : off_beta + half_h]), dim=-1)
    beta_logits = r_beu[..., :H].float() + beta_key.float()
    erase_logits = None if zero_erase else (
        r_beu[..., H : 2 * H].float() + torch.cat((r_wp[0, ..., off_erase : off_erase + half_h], r_wp[1, ..., off_erase : off_erase + half_h]), dim=-1).float()
    )
    from models.utils.causalKernelMixer import _fused_read_write_decay_h47_coupled_prep
    _, _, td_r = _fused_read_write_decay_h47_coupled_prep(
        read_logits, write_logits, decay_logits, r_prior, beta_logits, erase_logits, rep_s,
        use_softerase=(not zero_erase), zero_erase=zero_erase,
        use_h47_steep_shifted=True, use_leaky_silu_slot=False, use_h47_leaky_silu_slot=True,
        use_h47_antijensen_decay=True, h47_prior_floor=floor,
    )
    g_td = torch.randn_like(td_t)
    (td_t * g_td).sum().backward()
    (td_r * g_td).sum().backward()
    assert (t_td.grad - r_td.grad).abs().max().item() < 1e-5
    assert (t_prior.grad - r_prior.grad).abs().max().item() < 5e-4
    if zero_erase:
        assert t_beu.grad.abs().max().item() == 0.0
    else:
        assert (t_beu.grad - r_beu.grad).abs().max().item() < 5e-4
        assert (t_wp.grad[..., off_erase : off_erase + half_h] - r_wp.grad[..., off_erase : off_erase + half_h]).abs().max().item() < 5e-4


@pytest.mark.skipif(not (torch.cuda.is_available() and _HAS_TRITON), reason="CUDA+Triton required")
@pytest.mark.parametrize("plan", ["plan_a", "plan_b"])
def test_v11_full_model_cpu_cuda_fwd_bwd_parity(plan):
    cfg = _make_v11_cfg(plan)
    torch.manual_seed(2027)
    m_cpu = IrisForCausalLM(cfg).train()
    m_gpu = IrisForCausalLM(cfg).cuda().train()
    _perturb_v11_weights(m_cpu, m_gpu)

    x = torch.randint(0, cfg.vocab_size, (2, 32))
    y = torch.randint(0, cfg.vocab_size, (2, 32))

    out_c = m_cpu(x, labels=y)
    out_c.loss.backward()
    out_g = m_gpu(x.cuda(), labels=y.cuda())
    out_g.loss.backward()

    assert abs(out_c.loss.item() - out_g.loss.item()) < 2e-4
    for (nc, pc), (ng, pg) in zip(m_cpu.named_parameters(), m_gpu.named_parameters()):
        assert nc == ng
        assert pc.grad is not None and pg.grad is not None, f"Missing grad for {nc}"
        assert torch.isfinite(pg.grad).all(), f"Non-finite CUDA grad for {nc}"
        err = (pc.grad.float() - pg.grad.cpu().float()).abs().max().item()
        assert err < 2e-3, f"{plan} grad mismatch on {nc}: {err}"


@pytest.mark.parametrize("plan", ["plan_a", "plan_b"])
def test_v11_strict_causality_after_optimizer_step(plan):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = _make_v11_cfg(plan)
    torch.manual_seed(77)
    m = IrisForCausalLM(cfg).to(device).train()
    _perturb_v11_weights(m)

    p = dict(
        peak_lr=2e-3,
        hidden_lr_multiplier=2.0,
        optimizer=dict(learning_rate=2e-3, weight_decay=0.1, momentum=0.95, nesterov=True, ns_steps=5, beta1=0.9, beta2=0.95, epsilon=1e-8),
    )
    opt = core.make_optimizer(m, p)
    x_tr = torch.randint(0, cfg.vocab_size, (2, 32), device=device)
    y_tr = torch.randint(0, cfg.vocab_size, (2, 32), device=device)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        loss = m(x_tr, labels=y_tr).loss
        loss.backward()
        for nm, pv in m.named_parameters():
            assert pv.grad is not None and torch.isfinite(pv.grad).all(), f"Bad grad {nm}"
        opt.step()

    m.eval()
    x1 = torch.randint(0, cfg.vocab_size, (2, 32), device=device)
    x2 = x1.clone()
    x2[:, 16:] = (x2[:, 16:] + 71) % cfg.vocab_size
    with torch.no_grad():
        l1 = m(x1).logits.float()
        l2 = m(x2).logits.float()
    assert (l1[:, :16] - l2[:, :16]).abs().max().item() == 0.0
    assert (l1[:, 16:] - l2[:, 16:]).abs().max().item() > 1e-3


@pytest.mark.parametrize("plan", ["plan_a", "plan_b"])
def test_v11_incremental_use_cache_zero_extra_state(plan):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = _make_v11_cfg(plan)
    torch.manual_seed(99)
    m = IrisForCausalLM(cfg).to(device).eval()
    _perturb_v11_weights(m)

    x = torch.randint(0, cfg.vocab_size, (2, 18), device=device)
    with torch.no_grad():
        full_logits = m(x).logits.float()
        # Prefill 10 tokens, then decode 8 tokens one-by-one
        out = m(x[:, :10], use_cache=True)
        past = out.past_key_values
        assert len(past) == cfg.num_hidden_layers
        # Zero extra recurrent cache state: still exactly 3 tensors per layer (conv, state, dc_state)
        for layer_cache in past:
            assert len(layer_cache) == 3
        step_logits = [out.logits.float()]
        for t in range(10, 18):
            out = m(x[:, t : t + 1], past_key_values=past, use_cache=True)
            past = out.past_key_values
            step_logits.append(out.logits.float())
        inc_logits = torch.cat(step_logits, dim=1)
    assert (full_logits - inc_logits).abs().max().item() < 2e-4


@pytest.mark.parametrize("plan", ["plan_a", "plan_b"])
def test_v11_recompute_blocks_exact_parity(plan):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = _make_v11_cfg(plan)
    torch.manual_seed(314)
    m_ref = IrisForCausalLM(cfg).to(device).train()
    m_rec = IrisForCausalLM(cfg).to(device).train()
    _perturb_v11_weights(m_ref, m_rec)
    train_mod.enable_recompute(m_rec, cfg.num_hidden_layers)

    x = torch.randint(0, cfg.vocab_size, (2, 24), device=device)
    y = torch.randint(0, cfg.vocab_size, (2, 24), device=device)

    l_ref = m_ref(x, labels=y).loss
    l_ref.backward()
    l_rec = m_rec(x, labels=y).loss
    l_rec.backward()

    assert abs(l_ref.item() - l_rec.item()) < 1e-5
    for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_rec.named_parameters()):
        assert n1 == n2
        err = (p1.grad.float() - p2.grad.float()).abs().max().item()
        assert err < 2e-4, f"Recompute grad mismatch on {n1}: {err}"


@pytest.mark.parametrize("mup_enabled", [False, True])
def test_v11_optimizer_routing_and_mup_compatibility(mup_enabled):
    cfg = _make_v11_cfg("plan_a")
    m = IrisForCausalLM(cfg)
    p = dict(
        peak_lr=2.5e-3,
        hidden_lr_multiplier=2.0,
        optimizer=dict(learning_rate=2.5e-3, weight_decay=0.1, momentum=0.95, nesterov=True, ns_steps=5, beta1=0.9, beta2=0.95, epsilon=1e-8),
    )
    if mup_enabled:
        p["mup"] = dict(enabled=True, base_width=512, width_mult=1.0, width_factor=1.0, embed_lr_scale=1.0, state_lr_scale=1.0)
    opt = core.make_optimizer(m, p)
    adam_ids = set()
    all_ids = []
    for g in opt.param_groups:
        all_ids.extend(id(x) for x in g["params"])
        if not g["use_muon"]:
            adam_ids.update(id(x) for x in g["params"])
    req = [x for x in m.parameters() if x.requires_grad]
    assert len(all_ids) == len(set(all_ids)) == len(req)
    for li in (2, 3):
        assert id(m.block[li].vprev_gate.weight) in adam_ids


@pytest.mark.skipif(not (torch.cuda.is_available() and _HAS_TRITON), reason="CUDA+Triton required")
def test_v11_fp16_amp_gradscaler_sm70_safety():
    """Verify FP16 AMP + GradScaler stability (matches V100 10B training precision)."""
    cfg = _make_v11_cfg("plan_a")
    torch.manual_seed(2027)
    m = IrisForCausalLM(cfg).cuda().train()
    p = dict(
        peak_lr=2.5e-3,
        hidden_lr_multiplier=2.0,
        optimizer=dict(learning_rate=2.5e-3, weight_decay=0.1, momentum=0.95, nesterov=True, ns_steps=5, beta1=0.9, beta2=0.95, epsilon=1e-8),
    )
    opt = core.make_optimizer(m, p)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)
    x = torch.randint(0, cfg.vocab_size, (2, 32), device="cuda")
    y = torch.randint(0, cfg.vocab_size, (2, 32), device="cuda")
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            loss = m(x, labels=y).loss
        assert torch.isfinite(loss)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        for nm, pv in m.named_parameters():
            assert pv.grad is not None and torch.isfinite(pv.grad).all(), f"FP16 bad grad {nm}"
        scaler.step(opt)
        scaler.update()


@pytest.mark.skipif(not (torch.cuda.is_available() and _HAS_TRITON), reason="CUDA+Triton required")
def test_v11_triton_kernels_zero_register_spill():
    """Compile production-width v11 Triton kernels and assert 0B register spill / 0 PTX .local."""
    cfg = _make_v11_cfg("plan_a", n_layer=3, hidden=512, heads=8, slots=64, intermediate_size=1344, decay_lora_rank=64, out_gate_rank=96, value_gate_rank=64)
    m = IrisForCausalLM(cfg).cuda().train()
    _perturb_v11_weights(m)
    x = torch.randint(0, cfg.vocab_size, (2, 64), device="cuda")
    y = torch.randint(0, cfg.vocab_size, (2, 64), device="cuda")
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss = m(x, labels=y).loss
    loss.backward()
    torch.cuda.synchronize()

    for kobj in (
        _dual_anchor_blend_fwd_kernel,
        _dual_anchor_blend_bwd_kernel,
        _read_write_decay_prep_band_fwd_kernel,
        _write_decay_prep_band_bwd_kernel,
    ):
        found = 0
        for cache_dict in kobj.device_caches.values():
            sub = cache_dict[0] if isinstance(cache_dict, tuple) else cache_dict
            for compiled in sub.values():
                found += 1
                spills = getattr(compiled, "n_spills", 0)
                assert spills == 0, f"Kernel {kobj} spilled {spills} bytes!"
                ptx = compiled.asm.get("ptx", "") if hasattr(compiled, "asm") else ""
                assert ".local" not in ptx, f"Kernel {kobj} emitted PTX .local!"
        assert found > 0, f"Expected compiled cache for {kobj}"
