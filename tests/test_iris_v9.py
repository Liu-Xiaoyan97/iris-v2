"""Comprehensive unit, parity, causality, cache, recompute, optimizer & zero-spill Triton tests for Iris-1C-v9."""
from __future__ import annotations

import math
import pytest
import torch
from torch.nn import functional as F

import train as train_mod
from models import IrisConfig, IrisForCausalLM
from models.modeling_iris import (
    _FusedRowNormTiedWeight,
    _rownorm_apply_scale_fwd_kernel,
    _rownorm_mean_bwd_dot_kernel,
    _rownorm_mean_bwd_dw_kernel,
    _rownorm_rms_fwd_kernel,
    _rownorm_unit_bwd_kernel,
    _rownorm_unit_fwd_kernel,
)
from models.utils.causalKernelMixer import (
    _FusedAdd2Tanh,
    _FusedAddStrided,
    _FusedPrevOgProj,
    _FusedReadWriteDecayPrepBand,
    _HAS_TRITON,
    _add2_tanh_bwd_kernel,
    _add2_tanh_fwd_kernel,
    _add3_strided_fwd_kernel,
    _read_prep_band_bwd_kernel,
    _read_write_decay_prep_band_fwd_kernel,
    _write_decay_prep_band_bwd_kernel,
)
from training import core


def _make_v8_plan_a_cfg(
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
    )
    base.update(kw)
    return IrisConfig(**base)


def _make_v9_cfg(plan: str = "plan_a", **kw) -> IrisConfig:
    if plan == "plan_a":
        v9_base = dict(
            tied_lm_head_norm_mode="unit_inv_sqrt_c",
            we_init_mode="rwkv7_1e4",
            use_pre_head_adapter=True,
            use_prev_og_to_decay_vg=True,
            use_h47_leaky_silu_slot=True,
        )
    elif plan == "plan_b":
        v9_base = dict(
            tied_lm_head_norm_mode="mean_rms",
            we_init_mode="std_inv_sqrt_c",
            use_pre_head_adapter=False,
            use_prev_og_to_decay_vg=False,
            use_h47_leaky_silu_slot=False,
        )
    else:
        raise ValueError(f"Unknown plan: {plan!r}")
    v9_base.update(kw)
    return _make_v8_plan_a_cfg(**v9_base)


def _perturb_v9_zero_weights(m_cpu: IrisForCausalLM, m_gpu: IrisForCausalLM | None = None):
    """Non-zero perturb all zero-initialized v7/v8/v9 weights so every path is active."""
    with torch.no_grad():
        torch.manual_seed(202701)
        if m_cpu.lm_head.bias is not None:
            m_cpu.lm_head.bias.normal_(0.0, 0.2)
            if m_gpu is not None:
                m_gpu.lm_head.bias.copy_(m_cpu.lm_head.bias)
        if m_cpu.lm_head_log_scale is not None:
            m_cpu.lm_head_log_scale.fill_(0.35)
            if m_gpu is not None:
                m_gpu.lm_head_log_scale.copy_(m_cpu.lm_head_log_scale)
        if m_cpu.head_adapt is not None:
            m_cpu.head_adapt.weight.normal_(0.0, 0.08)
            if m_gpu is not None:
                m_gpu.head_adapt.weight.copy_(m_cpu.head_adapt.weight)
        pairs = (
            zip(m_cpu.block, m_gpu.block)
            if m_gpu is not None
            else [(b, None) for b in m_cpu.block]
        )
        for blk_c, blk_g in pairs:
            for attr in (
                "write_strength_proj",
                "write_strength_key_proj",
                "erase_proj",
                "erase_key_proj",
            ):
                lc = getattr(blk_c.mixer.causal_split_projection, attr)
                lg = (
                    getattr(blk_g.mixer.causal_split_projection, attr)
                    if blk_g is not None
                    else None
                )
                if lc is not None:
                    lc.weight.normal_(0.0, 0.1)
                    if lg is not None:
                        lg.weight.copy_(lc.weight)
                    if lc.bias is not None:
                        lc.bias.normal_(0.0, 0.2)
                        if lg is not None:
                            lg.bias.copy_(lc.bias)
            for attr in (
                "out_proj",
                "history_proj",
                "state_energy_proj",
                "dc_proj_short",
                "agree_energy_proj",
                "cg_direct_skip",
                "og_direct_skip",
                "prev_ec_beta_proj",
                "prev_ec_erase_proj",
                "prev_ec_og_proj",
                "prev_ec_decay_proj",
                "prev_ec_vg_proj",
                "prev_ec_og_skip",
                "prev_ec_cg_skip",
                "prev_og_highway_proj",
                "prev_og_beta_proj",
                "prev_og_erase_proj",
                "prev_og_decay_proj",
                "prev_og_vg_proj",
            ):
                lc = getattr(blk_c.mixer, attr, None)
                lg = getattr(blk_g.mixer, attr, None) if blk_g is not None else None
                if lc is not None:
                    lc.weight.normal_(0.0, 0.08)
                    if lg is not None:
                        lg.weight.copy_(lc.weight)
            blk_c.mixer.state_gate_w.normal_(0.0, 0.1)
            if blk_g is not None:
                blk_g.mixer.state_gate_w.copy_(blk_c.mixer.state_gate_w)
            if blk_c.mixer.ec_bus_alpha is not None:
                blk_c.mixer.ec_bus_alpha.normal_(0.0, 0.4)
                if blk_g is not None:
                    blk_g.mixer.ec_bus_alpha.copy_(blk_c.mixer.ec_bus_alpha)


def test_v9_config_defaults_and_validation():
    cfg = _make_v8_plan_a_cfg()
    assert cfg.tied_lm_head_norm_mode == "none"
    assert cfg.we_init_mode == "rwkv7_1e4"
    assert cfg.use_pre_head_adapter is False
    assert cfg.use_prev_og_to_decay_vg is False
    assert cfg.use_h47_leaky_silu_slot is False

    with pytest.raises(ValueError):
        _make_v8_plan_a_cfg(tied_lm_head_norm_mode="bogus")
    with pytest.raises(ValueError):
        _make_v8_plan_a_cfg(tied_lm_head_norm_mode="unit_inv_sqrt_c", tie_word_embeddings=False)
    with pytest.raises(ValueError):
        _make_v8_plan_a_cfg(we_init_mode="bogus")
    with pytest.raises(ValueError):
        _make_v8_plan_a_cfg(
            use_prev_og_to_decay_vg=True,
            use_cross_layer_control_bus=False,
            use_ec_cumulative_bus=False,
        )
    with pytest.raises(ValueError):
        _make_v8_plan_a_cfg(use_h47_leaky_silu_slot=True, use_leaky_silu_slot=True)
    with pytest.raises(ValueError):
        _make_v8_plan_a_cfg(
            use_h47_leaky_silu_slot=True,
            use_h47_sparse_coupled_erase=False,
            use_dual_key_softerase=False,
            use_h47_steep_shifted_erase=False,
            use_cross_layer_control_bus=False,
            use_ec_cumulative_bus=False,
        )


def test_v9_backward_compat_default_off():
    """With all v9 options at defaults, model has zero v9 params and exact v8 behavior."""
    cfg = _make_v8_plan_a_cfg()
    torch.manual_seed(42)
    m = IrisForCausalLM(cfg).eval()
    names = [n for n, _ in m.named_parameters()]
    assert m.lm_head_log_scale is None
    assert m.head_adapt is None
    for forbidden in ("lm_head_log_scale", "head_adapt", "prev_og_decay_proj", "prev_og_vg_proj"):
        assert not any(forbidden in n for n in names), f"Unexpected v9 param {forbidden} when default off"
    assert m.we.weight.abs().max().item() <= 1e-4 + 1e-7
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    with torch.no_grad():
        logits = m(x).logits
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("plan", ["plan_a", "plan_b"])
def test_v9_strict_causality_after_step_and_cache_cpu(plan: str):
    """After a real CountedMuon.step(), strict FP32 causality == 0.0 and use_cache adds 0 extra state."""
    cfg = _make_v9_cfg(plan=plan, n_layer=3)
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
    opt.zero_grad(set_to_none=True)
    loss = m(x_tr, labels=y_tr).loss
    loss.backward()
    opt.step()

    m.eval()
    x1 = torch.randint(0, cfg.vocab_size, (2, 16))
    x2 = x1.clone()
    x2[:, 7:] = (x2[:, 7:] + 13) % cfg.vocab_size

    with torch.no_grad():
        y1 = m(x1).logits
        y2 = m(x2).logits
        diff_prefix = (y1[:, :7] - y2[:, :7]).abs().max().item()
        diff_suffix = (y1[:, 7:] - y2[:, 7:]).abs().max().item()
        assert diff_prefix == 0.0, f"Causality violation ({plan}): {diff_prefix}"
        assert diff_suffix > 1e-3, f"Suffix unexpectedly invariant ({plan}): {diff_suffix}"

        # Incremental use_cache=True equivalence vs full forward & zero extra cache tensors vs v7/v8
        past = None
        step_logits = []
        for t in range(x1.size(1)):
            out = m(x1[:, t : t + 1], past_key_values=past, use_cache=True)
            step_logits.append(out.logits)
            past = out.past_key_values
        assert len(past) == cfg.num_hidden_layers
        for layer_cache in past:
            assert len(layer_cache) == 3
        y_inc = torch.cat(step_logits, dim=1)
        max_cache_err = (y1 - y_inc).abs().max().item()
        assert max_cache_err < 1e-4, f"Cache mismatch ({plan}): {max_cache_err}"

        # Also verify generate() runs cleanly with row-norm head + head_adapt
        gen = m.generate(x1[:1, :4], max_new_tokens=3, temperature=0.0)
        assert gen.shape == (1, 7)

        # Verify evaluate.py score / score_lambada match forward() via model.project_logits()
        import numpy as np
        import evaluate as eval_mod

        h1, _ = m.forward_hidden(x1)
        assert (m.project_logits(h1) - y1).abs().max().item() < 1e-6
        y_lbl = torch.roll(x1, -1, dims=1)
        y_lbl[:, -1] = -100
        res_score = eval_mod.score(
            m,
            (x1.numpy(), y_lbl.numpy(), np.array([0, 1]), np.array([15, 15])),
            batch_size=2,
            device=torch.device("cpu"),
        )
        ref_nll = F.cross_entropy(
            y1[:, :-1].reshape(-1, cfg.vocab_size).double(),
            y_lbl[:, :-1].reshape(-1).long(),
        ).item()
        assert abs(math.log(res_score["ppl"]) - ref_nll) < 1e-6, (
            f"evaluate.score mismatch ({plan}): {math.log(res_score['ppl'])} vs {ref_nll}"
        )


@pytest.mark.parametrize("plan", ["plan_a", "plan_b"])
def test_v9_init_optimizer_routing_and_recompute_cpu(plan: str):
    cfg = _make_v9_cfg(plan=plan, n_layer=3)
    torch.manual_seed(2027)
    m = IrisForCausalLM(cfg)

    assert m.lm_head_log_scale is not None
    assert torch.allclose(m.lm_head_log_scale, torch.zeros_like(m.lm_head_log_scale))
    if plan == "plan_a":
        assert m.we.weight.abs().max().item() <= 1e-4 + 1e-7
        assert m.head_adapt is not None
        assert torch.allclose(m.head_adapt.weight, torch.zeros_like(m.head_adapt.weight))
        assert m.block[0].mixer.prev_og_decay_proj is None
        assert m.block[0].mixer.prev_og_vg_proj is None
        for l in (1, 2):
            mx = m.block[l].mixer
            assert mx.prev_og_decay_proj is not None and mx.prev_og_vg_proj is not None
            assert torch.allclose(mx.prev_og_decay_proj.weight, torch.zeros_like(mx.prev_og_decay_proj.weight))
            assert torch.allclose(mx.prev_og_vg_proj.weight, torch.zeros_like(mx.prev_og_vg_proj.weight))
    else:
        expected_std = 0.5 / math.sqrt(cfg.hidden_size)
        got_std = m.we.weight.std().item()
        assert abs(got_std - expected_std) / expected_std < 0.05
        assert m.head_adapt is None
        for blk in m.block:
            assert blk.mixer.prev_og_decay_proj is None
            assert blk.mixer.prev_og_vg_proj is None

    # Standard & MuP optimizer routing check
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
    muon_ids = {id(p) for g in opt.param_groups if g.get("use_muon") for p in g["params"]}
    adam_ids = {id(p) for g in opt.param_groups if not g.get("use_muon") for p in g["params"]}
    assert id(m.lm_head_log_scale) in adam_ids
    if plan == "plan_a":
        assert id(m.head_adapt.weight) in muon_ids
        for l in (1, 2):
            assert id(m.block[l].mixer.prev_og_decay_proj.weight) in muon_ids
            assert id(m.block[l].mixer.prev_og_vg_proj.weight) in muon_ids

    # 1-step full gradient coverage + activation recompute parity
    _perturb_v9_zero_weights(m)
    m_ckpt = IrisForCausalLM(cfg)
    m_ckpt.load_state_dict(m.state_dict())
    train_mod.enable_recompute(m_ckpt, 2)

    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    loss_ref = m(x, labels=y).loss
    loss_ckpt = m_ckpt(x, labels=y).loss
    assert abs(loss_ref.item() - loss_ckpt.item()) < 1e-6

    loss_ref.backward()
    loss_ckpt.backward()
    for (n1, p1), (n2, p2) in zip(m.named_parameters(), m_ckpt.named_parameters()):
        assert n1 == n2
        assert p1.grad is not None and torch.isfinite(p1.grad).all(), f"Bad grad on {n1}"
        assert (p1.grad - p2.grad).abs().max().item() < 1e-5, f"Recompute grad mismatch on {n1}"
    opt.step()


@pytest.mark.skipif(not (torch.cuda.is_available() and _HAS_TRITON), reason="CUDA + Triton required")
@pytest.mark.parametrize("plan", ["plan_a", "plan_b"])
def test_v9_cuda_fused_vs_cpu_reference_parity(plan: str):
    """Full Iris-1C-v9 CUDA fused fast path matches CPU FP32 reference in fwd, bwd, cache & recompute."""
    cfg = _make_v9_cfg(plan=plan, n_layer=3, hidden=128, heads=8, slots=16)
    torch.manual_seed(77)
    m_cpu = IrisForCausalLM(cfg).float()
    m_gpu = IrisForCausalLM(cfg).float().cuda()
    m_gpu.load_state_dict(m_cpu.state_dict())
    _perturb_v9_zero_weights(m_cpu, m_gpu)

    x_cpu = torch.randint(0, cfg.vocab_size, (2, 32))
    y_cpu = torch.randint(0, cfg.vocab_size, (2, 32))
    x_gpu, y_gpu = x_cpu.cuda(), y_cpu.cuda()

    with torch.no_grad():
        logits_c = m_cpu(x_cpu).logits
        logits_g = m_gpu(x_gpu).logits
        fwd_err = (logits_c - logits_g.cpu()).abs().max().item()
        assert fwd_err < 1e-4, f"CUDA fused vs CPU fwd mismatch ({plan}): {fwd_err}"

    out_c = m_cpu(x_cpu, labels=y_cpu)
    out_g = m_gpu(x_gpu, labels=y_gpu)
    loss_err = abs(out_c.loss.item() - out_g.loss.item())
    assert loss_err < 1e-4, f"CUDA fused vs CPU loss mismatch ({plan}): {loss_err}"

    out_c.loss.backward()
    out_g.loss.backward()
    worst_name, worst_err = "", 0.0
    for (nc, pc), (ng, pg) in zip(m_cpu.named_parameters(), m_gpu.named_parameters()):
        assert nc == ng
        assert pg.grad is not None, f"Missing CUDA grad on {ng}"
        err = (pc.grad - pg.grad.cpu()).abs().max().item()
        if err > worst_err:
            worst_err, worst_name = err, nc
    assert worst_err < 1e-3, f"CUDA fused vs CPU grad mismatch ({plan}) on {worst_name}: {worst_err}"

    # CUDA use_cache=True incremental equivalence
    m_gpu.eval()
    with torch.no_grad():
        y_full = m_gpu(x_gpu).logits
        past = None
        steps = []
        for t in range(x_gpu.size(1)):
            o = m_gpu(x_gpu[:, t : t + 1], past_key_values=past, use_cache=True)
            steps.append(o.logits)
            past = o.past_key_values
        y_inc = torch.cat(steps, dim=1)
        cache_err = (y_full - y_inc).abs().max().item()
        assert cache_err < 1e-4, f"CUDA cache mismatch ({plan}): {cache_err}"

    # CUDA strict causality check
    x_gpu2 = x_gpu.clone()
    x_gpu2[:, 15:] = (x_gpu2[:, 15:] + 19) % cfg.vocab_size
    with torch.no_grad():
        c1 = m_gpu(x_gpu).logits
        c2 = m_gpu(x_gpu2).logits
        assert (c1[:, :15] - c2[:, :15]).abs().max().item() == 0.0
        assert (c1[:, 15:] - c2[:, 15:]).abs().max().item() > 1e-3

    # CUDA activation checkpointing parity
    m_ckpt = IrisForCausalLM(cfg).float().cuda()
    m_ckpt.load_state_dict(m_gpu.state_dict())
    train_mod.enable_recompute(m_ckpt, 2)
    m_gpu.train()
    m_gpu.zero_grad(set_to_none=True)
    l_base = m_gpu(x_gpu, labels=y_gpu).loss
    l_ckpt = m_ckpt(x_gpu, labels=y_gpu).loss
    assert abs(l_base.item() - l_ckpt.item()) < 1e-5
    l_base.backward()
    l_ckpt.backward()
    for (n1, p1), (n2, p2) in zip(m_gpu.named_parameters(), m_ckpt.named_parameters()):
        assert (p1.grad - p2.grad).abs().max().item() < 1e-4, f"CUDA recompute mismatch on {n1}"

    # FP16 AMP safety (V100 SM70 compatibility)
    m_gpu.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        l16 = m_gpu(x_gpu, labels=y_gpu).loss
    l16.backward()
    assert math.isfinite(l16.item())
    for nm, p in m_gpu.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Non-finite FP16 grad on {nm}"


@pytest.mark.skipif(not (torch.cuda.is_available() and _HAS_TRITON), reason="CUDA + Triton required")
def test_v9_individual_kernels_grad_parity():
    """Exact FP32 forward & backward parity for every new/modified Iris-1C-v9 Triton kernel."""
    torch.manual_seed(202709)

    # 1. _FusedRowNormTiedWeight (both modes, power-of-2 & non-power-of-2 C, clamped & unclamped s)
    for mode in ("unit_inv_sqrt_c", "mean_rms"):
        for V, C, s_init in ((307, 128, 0.27), (513, 192, -0.41), (257, 512, 4.5)):
            w = (0.04 * torch.randn(V, C, device="cuda")).requires_grad_(True)
            s = torch.tensor([s_init], device="cuda", requires_grad=True)
            wr = w.detach().clone().requires_grad_(True)
            sr = s.detach().clone().requires_grad_(True)

            eps = 1e-12 if mode == "unit_inv_sqrt_c" else 1e-8
            r_rms = wr.square().mean(dim=-1, keepdim=True).add(eps).sqrt()
            if mode == "unit_inv_sqrt_c":
                sc_r = (0.5 / math.sqrt(float(C))) * torch.exp(sr.clamp(-4.0, 4.0))
            else:
                sc_r = r_rms.mean() * torch.exp(sr.clamp(-4.0, 4.0))
            y_r = wr * (sc_r / r_rms)
            y_t = _FusedRowNormTiedWeight.apply(w, s, mode)
            assert (y_r - y_t).abs().max().item() < 1e-5, f"RowNorm fwd mismatch ({mode}, {V}x{C})"

            dy = torch.randn_like(y_r)
            y_r.backward(dy)
            y_t.backward(dy)
            dw_err = (wr.grad - w.grad).abs().max().item()
            ds_err = (sr.grad - s.grad).abs().max().item()
            assert dw_err < 1e-4, f"RowNorm dw mismatch ({mode}, {V}x{C}, s={s_init}): {dw_err}"
            assert ds_err < 2e-3, f"RowNorm ds mismatch ({mode}, {V}x{C}, s={s_init}): {ds_err}"

    # 2. _FusedPrevOgProj with 5 stacked weights (hw, beta, erase, decay, vg)
    B, T, R_o, H, R_d, R_v = 2, 24, 32, 8, 16, 16
    og = torch.randn(B, T, R_o, device="cuda", requires_grad=True)
    w_hw = (0.05 * torch.randn(R_o, R_o, device="cuda")).requires_grad_(True)
    w_b = (0.05 * torch.randn(H, R_o, device="cuda")).requires_grad_(True)
    w_e = (0.05 * torch.randn(H, R_o, device="cuda")).requires_grad_(True)
    w_d = (0.05 * torch.randn(R_d, R_o, device="cuda")).requires_grad_(True)
    w_v = (0.05 * torch.randn(R_v, R_o, device="cuda")).requires_grad_(True)
    rr = [t.detach().clone().requires_grad_(True) for t in (og, w_hw, w_b, w_e, w_d, w_v)]
    out_r = (
        F.linear(rr[0], rr[1]),
        torch.cat((F.linear(rr[0], rr[2]), F.linear(rr[0], rr[3])), dim=-1),
        F.linear(rr[0], rr[4]),
        F.linear(rr[0], rr[5]),
    )
    out_t = _FusedPrevOgProj.apply(og, w_hw, w_b, w_e, w_d, w_v)
    gs = [torch.randn_like(o) for o in out_r]
    for o_r, o_t in zip(out_r, out_t):
        assert (o_r - o_t).abs().max().item() < 1e-4
    sum((o_r * g).sum() for o_r, g in zip(out_r, gs)).backward()
    sum((o_t * g).sum() for o_t, g in zip(out_t, gs)).backward()
    for idx, (tr, tt) in enumerate(zip(rr, (og, w_hw, w_b, w_e, w_d, w_v))):
        assert (tr.grad - tt.grad).abs().max().item() < 2e-4, f"PrevOgProj5 grad mismatch idx={idx}"

    # 3. 3-way strided _FusedAdd2Tanh & strided-a _FusedAddStrided
    a_full = torch.randn(B, T, R_v + 24, device="cuda", requires_grad=True)
    b_full = torch.randn(B, T, R_v + 32, device="cuda", requires_grad=True)
    c_full = torch.randn(B, T, R_v + 16, device="cuda", requires_grad=True)
    r3 = [t.detach().clone().requires_grad_(True) for t in (a_full, b_full, c_full)]
    y_t_r = torch.tanh(r3[0][:, :, 4 : 4 + R_v] + r3[1][:, :, 8 : 8 + R_v] + r3[2][:, :, 2 : 2 + R_v])
    y_t_t = _FusedAdd2Tanh.apply(
        a_full[:, :, 4 : 4 + R_v], b_full[:, :, 8 : 8 + R_v], c_full[:, :, 2 : 2 + R_v]
    )
    assert (y_t_r - y_t_t).abs().max().item() < 1e-5
    gy = torch.randn_like(y_t_r)
    y_t_r.backward(gy)
    y_t_t.backward(gy)
    for idx, (tr, tt) in enumerate(zip(r3, (a_full, b_full, c_full))):
        assert (tr.grad - tt.grad).abs().max().item() < 1e-4, f"Add3Tanh grad mismatch idx={idx}"

    a2_full = torch.randn(B, T, R_d + 20, device="cuda", requires_grad=True)
    b2_full = torch.randn(B, T, R_d + 12, device="cuda", requires_grad=True)
    r4 = [a2_full.detach().clone().requires_grad_(True), b2_full.detach().clone().requires_grad_(True)]
    s_r = r4[0][:, :, :R_d] + r4[1][:, :, 4 : 4 + R_d]
    s_t = _FusedAddStrided.apply(a2_full[:, :, :R_d], b2_full[:, :, 4 : 4 + R_d])
    assert (s_r - s_t).abs().max().item() < 1e-6
    gs2 = torch.randn_like(s_r)
    s_r.backward(gs2)
    s_t.backward(gs2)
    assert (r4[0].grad - a2_full.grad).abs().max().item() < 1e-5
    assert (r4[1].grad - b2_full.grad).abs().max().item() < 1e-5

    # 4. _FusedReadWriteDecayPrepBand with use_h47_leaky_silu_slot=True vs eager reference
    from models.utils.causalKernelMixer import _fused_read_write_decay_h47_coupled_prep
    M = 16
    half_h = H // 2
    half_gate = half_h * M
    rg0 = torch.randn(B, T, half_gate, device="cuda", requires_grad=True)
    rg1 = torch.randn(B, T, half_gate, device="cuda", requires_grad=True)
    wp = torch.randn(2, B, T, half_gate + 16 + half_h + half_h, device="cuda", requires_grad=True)
    td = torch.randn(2, B, T, half_gate, device="cuda", requires_grad=True)
    be_u = torch.randn(B, T, 2 * H, device="cuda", requires_grad=True)
    prior = torch.randn(1, 1, H, M, device="cuda", requires_grad=True)
    bb = torch.randn(H, device="cuda", requires_grad=True)
    be = torch.randn(H, device="cuda", requires_grad=True)
    rep = torch.randn(1, 1, half_h, 1, device="cuda", requires_grad=True)
    rb = torch.randn(1, 1, H, M, device="cuda", requires_grad=True)
    wb = torch.randn(1, 1, H, M, device="cuda", requires_grad=True)
    args_t = [rg0, rg1, wp, td, prior, bb, be, rep, rb, wb, be_u]
    args_r = [t.detach().clone().requires_grad_(True) for t in args_t]
    off_b = half_gate + 16
    off_e = off_b + half_h
    rw_t, w_t, td_t, _, _ = _FusedReadWriteDecayPrepBand.apply(
        rg0, rg1, wp, td, prior, bb, be, rep, rb, wb, H, M, off_b, off_e, True, False, be_u, True, True, False, True, False, True
    )
    rl_r = torch.cat((args_r[0].view(B, T, half_h, M), args_r[1].view(B, T, half_h, M)), dim=2)
    wl_r = torch.cat((args_r[2][0, :, :, :half_gate].view(B, T, half_h, M), args_r[2][1, :, :, :half_gate].view(B, T, half_h, M)), dim=2)
    td_in = torch.cat((args_r[3][0].view(B, T, half_h, M), args_r[3][1].view(B, T, half_h, M)), dim=2)
    bl_r = args_r[10][:, :, :H] + torch.cat((args_r[2][0, :, :, off_b:off_b+half_h], args_r[2][1, :, :, off_b:off_b+half_h]), dim=-1) + args_r[5]
    el_r = args_r[10][:, :, H:] + torch.cat((args_r[2][0, :, :, off_e:off_e+half_h], args_r[2][1, :, :, off_e:off_e+half_h]), dim=-1) + args_r[6]
    rw_r, w_r, td_r = _fused_read_write_decay_h47_coupled_prep(
        rl_r, wl_r, td_in, args_r[4], bl_r, el_r, args_r[7], args_r[8], args_r[9], True, False, True, False, True
    )
    assert (rw_t - rw_r).abs().max().item() < 1e-5
    assert (w_t - w_r).abs().max().item() < 1e-5
    assert (td_t - td_r).abs().max().item() < 1e-5
    g1, g2, g3 = torch.randn_like(rw_t), torch.randn_like(w_t), torch.randn_like(td_t)
    (rw_t * g1 + w_t * g2 + td_t * g3).sum().backward()
    (rw_r * g1 + w_r * g2 + td_r * g3).sum().backward()
    for nm, tr, tt in zip(("rg0", "rg1", "wp", "td", "prior", "bb", "be", "rep", "rb", "wb", "be_u"), args_r, args_t):
        if nm == "wp":
            # Middle [half_gate:off_b] decay_lora slice is owned by _FusedPackedTanh, not PrepBand
            assert (tr.grad[..., :half_gate] - tt.grad[..., :half_gate]).abs().max().item() < 1e-4, "PrepBand h47_leaky grad mismatch on wp[:half_gate]"
            assert (tr.grad[..., off_b:] - tt.grad[..., off_b:]).abs().max().item() < 1e-4, "PrepBand h47_leaky grad mismatch on wp[off_b:]"
        else:
            assert (tr.grad - tt.grad).abs().max().item() < 1e-4, f"PrepBand h47_leaky grad mismatch on {nm}"


@pytest.mark.skipif(not (torch.cuda.is_available() and _HAS_TRITON), reason="CUDA + Triton required")
def test_v9_triton_kernels_zero_register_spills():
    """Verify 0B register spills and 0 PTX .local across ALL new/modified v9 Triton kernels at production M=64, C=512 BF16."""
    kernels = [
        _rownorm_unit_fwd_kernel,
        _rownorm_unit_bwd_kernel,
        _rownorm_rms_fwd_kernel,
        _rownorm_apply_scale_fwd_kernel,
        _rownorm_mean_bwd_dot_kernel,
        _rownorm_mean_bwd_dw_kernel,
        _read_write_decay_prep_band_fwd_kernel,
        _read_prep_band_bwd_kernel,
        _write_decay_prep_band_bwd_kernel,
        _add3_strided_fwd_kernel,
        _add2_tanh_fwd_kernel,
        _add2_tanh_bwd_kernel,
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
        cfg = _make_v9_cfg(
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
            new_cks = list(after_map.values())
        assert new_cks, f"Kernel {kern.__name__} was not compiled at production C=512 M=64 BF16!"
        for ck in new_cks:
            spills = getattr(ck, "n_spills", None)
            if spills is None and hasattr(ck, "metadata"):
                spills = getattr(ck.metadata, "num_spills", 0)
            assert (spills or 0) == 0, f"Register spill in {kern.__name__}: spills={spills}"
            ptx = ck.asm.get("ptx", "") if hasattr(ck, "asm") else ""
            assert ".local" not in ptx, f"PTX .local spill detected in {kern.__name__}!"
            checked += 1
    assert checked >= len(kernels)
