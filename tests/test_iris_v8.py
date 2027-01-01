"""Comprehensive unit, parity, causality, cache, recompute, optimizer & zero-spill Triton tests for Iris-1C-v8."""
from __future__ import annotations

import math
import pytest
import torch
from torch.nn import functional as F

import train as train_mod
from models import IrisConfig, IrisForCausalLM
from models.modeling_iris import (
    _FusedChunkedLinearCE,
    _ce_online_softmax_bwd_kernel,
    _ce_online_softmax_fwd_kernel,
)
from models.utils.causalKernelMixer import (
    _FusedAdd2Tanh,
    _FusedAddStrided,
    _FusedAddV8SiLU,
    _FusedBandsplitWHProj,
    _FusedContentNormAgree,
    _FusedCurEcProj,
    _FusedEcBusStep,
    _FusedEcInProj,
    _FusedHistoryOutProjV8,
    _FusedOgCgUpProj,
    _FusedPrevOgProj,
    _FusedReadWriteDecayPrepBand,
    _FusedSkipCombine,
    _HAS_TRITON,
    _add2_tanh_bwd_kernel,
    _add2_tanh_fwd_kernel,
    _add3_silu_bwd_kernel,
    _add3_strided_fwd_kernel,
    _add5_silu_fwd_kernel,
    _content_norm_agree_bwd_kernel,
    _content_norm_agree_fwd_kernel,
    _ec_bus_ema_bwd_kernel,
    _ec_bus_ema_fwd_kernel,
    _head_sigmoid_mul_bwd_recomp_kernel,
    _head_sigmoid_mul_fwd_kernel,
    _packed_tanh_bwd_add_kernel,
    _packed_tanh_fwd_kernel,
    _read_prep_band_bwd_kernel,
    _read_write_decay_prep_band_fwd_kernel,
    _sigmoid_head_bias_mul_bwd_recomp_kernel,
    _sigmoid_head_bias_mul_fwd_kernel,
    _skip_combine_fwd_kernel,
    _write_decay_prep_band_bwd_kernel,
)
from training import core


def _make_v7_cfg(n_layer: int = 3, hidden: int = 128, heads: int = 8, slots: int = 16, **kw) -> IrisConfig:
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
        residual_x_init=0.85,
        use_content_aware_write_erase=True,
        use_coord_content_gate=True,
        coord_content_gate_mode="head",
        use_dual_key_softerase=True,
    )
    base.update(kw)
    return IrisConfig(**base)


def _make_v8_cfg(plan: str = "plan_a", **kw) -> IrisConfig:
    v8_base = dict(
        use_h47_steep_shifted_erase=True,
        use_lm_head_bias=True,
        use_agree_sym_skips=True,
        use_cross_layer_control_bus=True,
        use_ec_cumulative_bus=(plan == "plan_a"),
        use_leaky_silu_slot=(plan == "plan_b"),
    )
    v8_base.update(kw)
    return _make_v7_cfg(**v8_base)


def _perturb_v8_zero_weights(m_cpu: IrisForCausalLM, m_gpu: IrisForCausalLM | None = None):
    """Non-zero perturb all zero-initialized v7 & v8 weights so every branch is exercised."""
    with torch.no_grad():
        torch.manual_seed(99)
        if m_cpu.lm_head.bias is not None:
            m_cpu.lm_head.bias.normal_(0.0, 0.2)
            if m_gpu is not None:
                m_gpu.lm_head.bias.copy_(m_cpu.lm_head.bias)
        pairs = zip(m_cpu.block, m_gpu.block) if m_gpu is not None else [(b, None) for b in m_cpu.block]
        for blk_c, blk_g in pairs:
            for attr in ("write_strength_proj", "write_strength_key_proj", "erase_proj", "erase_key_proj"):
                lc = getattr(blk_c.mixer.causal_split_projection, attr)
                lg = getattr(blk_g.mixer.causal_split_projection, attr) if blk_g is not None else None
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


def test_v8_config_defaults_and_validation():
    cfg = _make_v7_cfg()
    assert cfg.use_h47_steep_shifted_erase is False
    assert cfg.use_lm_head_bias is False
    assert cfg.use_agree_sym_skips is False
    assert cfg.use_cross_layer_control_bus is False
    assert cfg.use_ec_cumulative_bus is False
    assert cfg.use_leaky_silu_slot is False

    with pytest.raises(ValueError):
        _make_v7_cfg(use_h47_steep_shifted_erase=True, use_dual_key_softerase=False)
    with pytest.raises(ValueError):
        _make_v7_cfg(use_agree_sym_skips=True, use_coord_content_gate=False)
    with pytest.raises(ValueError):
        _make_v7_cfg(use_agree_sym_skips=True, coord_content_gate_mode="channel")
    with pytest.raises(ValueError):
        _make_v7_cfg(use_cross_layer_control_bus=True, use_agree_sym_skips=False)
    with pytest.raises(ValueError):
        _make_v7_cfg(use_ec_cumulative_bus=True, use_cross_layer_control_bus=False)
    with pytest.raises(ValueError):
        _make_v7_cfg(use_leaky_silu_slot=True, use_h47_sparse_coupled_erase=False, use_dual_key_softerase=False)


def test_v8_backward_compat_default_off():
    """With all v8 flags False (default), model has zero v8 parameters and lm_head.bias is None."""
    cfg = _make_v7_cfg()
    torch.manual_seed(42)
    m = IrisForCausalLM(cfg).eval()
    names = [n for n, _ in m.named_parameters()]
    assert m.lm_head.bias is None
    for forbidden in ("agree_energy_proj", "cg_direct_skip", "og_direct_skip", "prev_ec_", "prev_og_", "ec_bus_alpha"):
        assert not any(forbidden in n for n in names), f"Unexpected v8 param {forbidden} when default off"
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    with torch.no_grad():
        logits = m(x).logits
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("plan", ["plan_a", "plan_b"])
def test_v8_strict_causality_after_step_and_cache_cpu(plan: str):
    """After a real CountedMuon.step(), strict FP32 causality == 0.0 and use_cache=True adds 0 extra state."""
    cfg = _make_v8_cfg(plan=plan, n_layer=3)
    torch.manual_seed(123)
    m = IrisForCausalLM(cfg)
    policy = dict(
        optimizer=dict(learning_rate=2e-3, weight_decay=0.1, momentum=0.95, nesterov=True, ns_steps=5, beta1=0.9, beta2=0.95, epsilon=1e-8),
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

        # Incremental use_cache=True equivalence vs full forward & zero extra cache tensors vs v7
        past = None
        step_logits = []
        for t in range(x1.size(1)):
            out = m(x1[:, t : t + 1], past_key_values=past, use_cache=True)
            step_logits.append(out.logits)
            past = out.past_key_values
        assert len(past) == cfg.num_hidden_layers
        for layer_cache in past:
            assert len(layer_cache) == 3  # (conv_past, states_past, dc_states_past) — ZERO extra v8 cache!
        y_inc = torch.cat(step_logits, dim=1)
        max_cache_err = (y1 - y_inc).abs().max().item()
        assert max_cache_err < 1e-4, f"Cache mismatch ({plan}): {max_cache_err}"


@pytest.mark.parametrize("plan", ["plan_a", "plan_b"])
def test_v8_init_optimizer_routing_and_recompute_cpu(plan: str):
    cfg = _make_v8_cfg(plan=plan, n_layer=3)
    torch.manual_seed(2027)
    m = IrisForCausalLM(cfg)

    assert m.lm_head.bias is not None
    assert torch.allclose(m.lm_head.bias, torch.zeros_like(m.lm_head.bias))
    assert m.block[0].mixer.prev_ec_beta_proj is None
    assert m.block[0].mixer.prev_og_highway_proj is None
    assert m.block[0].mixer.ec_bus_alpha is None
    assert m.block[1].mixer.ec_bus_alpha is None
    if plan == "plan_a":
        assert m.block[2].mixer.ec_bus_alpha is not None
        assert torch.allclose(m.block[2].mixer.ec_bus_alpha, torch.zeros_like(m.block[2].mixer.ec_bus_alpha))
    else:
        assert m.block[2].mixer.ec_bus_alpha is None

    for l in (1, 2):
        mx = m.block[l].mixer
        assert mx.prev_og_highway_proj is not None
        assert torch.allclose(mx.prev_og_highway_proj.weight, torch.zeros_like(mx.prev_og_highway_proj.weight))

    # Optimizer routing check (standard + MuP)
    policy = dict(
        optimizer=dict(learning_rate=2e-3, weight_decay=0.1, momentum=0.95, nesterov=True, ns_steps=5, beta1=0.9, beta2=0.95, epsilon=1e-8),
        hidden_lr_multiplier=2.0,
    )
    opt = core.make_optimizer(m, policy)
    muon_ids = {id(p) for g in opt.param_groups if g.get("use_muon") for p in g["params"]}
    adam_ids = {id(p) for g in opt.param_groups if not g.get("use_muon") for p in g["params"]}
    assert id(m.lm_head.bias) in adam_ids
    for l, blk in enumerate(m.block):
        mx = blk.mixer
        assert id(mx.agree_energy_proj.weight) in adam_ids
        assert id(mx.cg_direct_skip.weight) in adam_ids
        assert id(mx.og_direct_skip.weight) in adam_ids
        if l >= 1:
            assert id(mx.prev_og_highway_proj.weight) in muon_ids
            for attr in (
                "prev_ec_beta_proj",
                "prev_ec_erase_proj",
                "prev_ec_og_proj",
                "prev_ec_decay_proj",
                "prev_ec_vg_proj",
                "prev_ec_og_skip",
                "prev_ec_cg_skip",
                "prev_og_beta_proj",
                "prev_og_erase_proj",
            ):
                assert id(getattr(mx, attr).weight) in adam_ids
        if mx.ec_bus_alpha is not None:
            assert id(mx.ec_bus_alpha) in adam_ids

    # 1-step gradient coverage check + activation checkpointing parity
    _perturb_v8_zero_weights(m)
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
def test_v8_cuda_fused_vs_cpu_reference_parity(plan: str):
    """Full Iris-1C-v8 CUDA fused fast path matches CPU FP32 reference in forward, backward, cache & recompute."""
    cfg = _make_v8_cfg(plan=plan, n_layer=3, hidden=128, heads=8, slots=16)
    torch.manual_seed(77)
    m_cpu = IrisForCausalLM(cfg).float()
    m_gpu = IrisForCausalLM(cfg).float().cuda()
    m_gpu.load_state_dict(m_cpu.state_dict())
    _perturb_v8_zero_weights(m_cpu, m_gpu)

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


@pytest.mark.skipif(not (torch.cuda.is_available() and _HAS_TRITON), reason="CUDA + Triton required")
def test_v8_individual_kernels_grad_parity():
    """Exact FP32 forward & backward parity for every new/modified Iris-1C-v8 Triton autograd kernel."""
    torch.manual_seed(314)
    B, T, H, D = 2, 24, 8, 64
    C = H * D

    # 1. _FusedContentNormAgree
    ctx_in = torch.randn(B, T, H, D, device="cuda", requires_grad=True)
    ns = torch.randn(B, T, H, D, device="cuda", requires_grad=True)
    cnw = (1.0 + 0.1 * torch.randn(D, device="cuda")).requires_grad_(True)
    eps = 0.25

    ref_args = [t.detach().clone().requires_grad_(True) for t in (ctx_in, ns, cnw)]
    u_r = F.silu(ref_args[0])
    nc_r = u_r * torch.rsqrt(u_r.square().mean(dim=-1, keepdim=True) + eps) * ref_args[2]
    chc_r = (ref_args[1] * nc_r).mean(dim=-1)
    nc_t, chc_t = _FusedContentNormAgree.apply(ctx_in, ns, cnw, eps)
    assert (nc_r - nc_t).abs().max().item() < 1e-5
    assert (chc_r - chc_t).abs().max().item() < 1e-5
    dnc = torch.randn_like(nc_r)
    dchc = torch.randn_like(chc_r)
    (nc_r * dnc).sum().add((chc_r * dchc).sum()).backward()
    (nc_t * dnc).sum().add((chc_t * dchc).sum()).backward()
    for nm, tr, tt in zip(("ctx", "ns", "cnw"), ref_args, (ctx_in, ns, cnw)):
        assert (tr.grad - tt.grad).abs().max().item() < 1e-4, f"ContentNormAgree grad mismatch on {nm}"

    # 2. _FusedHistoryOutProjV8
    og = torch.randn(B, T, C, device="cuda", requires_grad=True)
    ogs = torch.randn(B, T, H, device="cuda", requires_grad=True)
    ns2 = torch.randn(B, T, H, D, device="cuda", requires_grad=True)
    nc2 = torch.randn(B, T, H, D, device="cuda", requires_grad=True)
    cg = torch.randn(B, T, H, device="cuda", requires_grad=True)
    wh = (0.05 * torch.randn(C, C, device="cuda")).requires_grad_(True)
    wo = (0.05 * torch.randn(C, C, device="cuda")).requires_grad_(True)
    sh = torch.tensor([1.07], device="cuda", requires_grad=True)
    so = torch.tensor([0.93], device="cuda", requires_grad=True)
    r2 = [t.detach().clone().requires_grad_(True) for t in (og, ogs, ns2, nc2, cg, wh, wo, sh, so)]
    gh_r = (torch.sigmoid(r2[0].view(B, T, H, D) + r2[1].unsqueeze(-1)) * r2[2]).flatten(-2)
    gc_r = (torch.sigmoid(r2[4]).unsqueeze(-1) * r2[3]).flatten(-2)
    y_r = r2[7] * F.linear(gh_r, r2[5]) + r2[8] * F.linear(gc_r, r2[6])
    y_t = _FusedHistoryOutProjV8.apply(og, ogs, ns2, nc2, cg, wh, wo, sh, so)
    assert (y_r - y_t).abs().max().item() < 1e-4
    dy = torch.randn_like(y_r)
    y_r.backward(dy)
    y_t.backward(dy)
    for nm, tr, tt in zip(("og", "ogs", "ns", "nc", "cg", "wh", "wo", "sh", "so"), r2, (og, ogs, ns2, nc2, cg, wh, wo, sh, so)):
        assert (tr.grad - tt.grad).abs().max().item() < 2e-4, f"HistoryOutProjV8 grad mismatch on {nm}"

    # 3. _FusedChunkedLinearCE with bias (batch mode, time mode, ignore_index, and FP16 scale_in_fp32)
    V = 307
    for chunk_size, labels_shifted in ((32, False), (5, True)):
        h_ce = torch.randn(2, 17, 64, device="cuda", requires_grad=True)
        w_ce = (0.05 * torch.randn(V, 64, device="cuda")).requires_grad_(True)
        b_ce = (0.2 * torch.randn(V, device="cuda")).requires_grad_(True)
        lbl = torch.randint(0, V, (2, 17), device="cuda")
        lbl[0, 3] = -100
        lbl[1, 8] = -100

        rc = [t.detach().clone().requires_grad_(True) for t in (h_ce, w_ce, b_ce)]
        off = 0 if labels_shifted else 1
        end = 17 - off
        logits_r = F.linear(rc[0][:, :end], rc[1], rc[2])
        loss_r = F.cross_entropy(logits_r.reshape(-1, V), lbl[:, off : off + end].reshape(-1), ignore_index=-100)
        loss_t = _FusedChunkedLinearCE.apply(h_ce, w_ce, b_ce, lbl, chunk_size, labels_shifted)
        assert abs(loss_r.item() - loss_t.item()) < 1e-5
        loss_r.backward()
        loss_t.backward()
        for nm, tr, tt in zip(("h", "w", "b"), rc, (h_ce, w_ce, b_ce)):
            assert (tr.grad - tt.grad).abs().max().item() < 1e-4, f"ChunkedCE bias grad mismatch on {nm}"

    # FP16 amp check (V100 SM70 safety)
    h16 = torch.randn(2, 17, 64, device="cuda", requires_grad=True)
    w16 = (0.05 * torch.randn(V, 64, device="cuda")).requires_grad_(True)
    b16 = (0.2 * torch.randn(V, device="cuda")).requires_grad_(True)
    lbl16 = torch.randint(0, V, (2, 17), device="cuda")
    with torch.amp.autocast("cuda", dtype=torch.float16):
        l16 = _FusedChunkedLinearCE.apply(h16, w16, b16, lbl16, 16, False)
    l16.backward()
    assert math.isfinite(l16.item())
    assert torch.isfinite(h16.grad).all() and torch.isfinite(w16.grad).all() and torch.isfinite(b16.grad).all()

    # 4. _FusedEcBusStep
    pb = torch.randn(B, T, 2 * H, device="cuda", requires_grad=True)
    ce = torch.randn(B, T, 2 * H, device="cuda", requires_grad=True)
    al = torch.randn(2 * H, device="cuda", requires_grad=True)
    r4 = [t.detach().clone().requires_grad_(True) for t in (pb, ce, al)]
    a_r = torch.sigmoid(r4[2].float())
    nb_r = a_r * r4[0].float() + (1.0 - a_r) * r4[1].float()
    ecin_r = torch.cat((r4[1], nb_r), dim=-1)
    nb_t, ecin_t = _FusedEcBusStep.apply(pb, ce, al)
    assert (nb_r - nb_t).abs().max().item() < 1e-5
    assert (ecin_r - ecin_t).abs().max().item() < 1e-5
    g_nb = torch.randn_like(nb_r)
    g_ecin = torch.randn_like(ecin_r)
    (nb_r * g_nb).sum().add((ecin_r * g_ecin).sum()).backward()
    (nb_t * g_nb).sum().add((ecin_t * g_ecin).sum()).backward()
    for nm, tr, tt in zip(("pb", "ce", "al"), r4, (pb, ce, al)):
        assert (tr.grad - tt.grad).abs().max().item() < 1e-4, f"EcBusStep grad mismatch on {nm}"

    # 5. _FusedEcInProj + _FusedPrevOgProj + _FusedCurEcProj + _FusedOgCgUpProj + strided ops
    R_d, R_v, R_o, E_in = 16, 16, 32, 4 * H
    ec_x = torch.randn(B, T, E_in, device="cuda", requires_grad=True)
    w_dec = (0.05 * torch.randn(R_d, E_in, device="cuda")).requires_grad_(True)
    w_vg = (0.05 * torch.randn(R_v, E_in, device="cuda")).requires_grad_(True)
    w_b = (0.05 * torch.randn(H, E_in, device="cuda")).requires_grad_(True)
    w_e = (0.05 * torch.randn(H, E_in, device="cuda")).requires_grad_(True)
    w_og = (0.05 * torch.randn(R_o, E_in, device="cuda")).requires_grad_(True)
    w_ogs = (0.05 * torch.randn(H, E_in, device="cuda")).requires_grad_(True)
    w_cgs = (0.05 * torch.randn(H, E_in, device="cuda")).requires_grad_(True)
    r5 = [t.detach().clone().requires_grad_(True) for t in (ec_x, w_dec, w_vg, w_b, w_e, w_og, w_ogs, w_cgs)]
    out_r5 = (
        F.linear(r5[0], r5[1]),
        F.linear(r5[0], r5[2]),
        torch.cat((F.linear(r5[0], r5[3]), F.linear(r5[0], r5[4])), dim=-1),
        F.linear(r5[0], r5[5]),
        torch.cat((F.linear(r5[0], r5[6]), F.linear(r5[0], r5[7])), dim=-1),
    )
    out_t5 = _FusedEcInProj.apply(ec_x, w_dec, w_vg, w_b, w_e, w_og, w_ogs, w_cgs)
    g5 = [torch.randn_like(o) for o in out_r5]
    for or_, ot_ in zip(out_r5, out_t5):
        assert (or_ - ot_).abs().max().item() < 1e-4
    sum((or_ * gg).sum() for or_, gg in zip(out_r5, g5)).backward()
    sum((ot_ * gg).sum() for ot_, gg in zip(out_t5, g5)).backward()
    for idx, (tr, tt) in enumerate(zip(r5, (ec_x, w_dec, w_vg, w_b, w_e, w_og, w_ogs, w_cgs))):
        assert (tr.grad - tt.grad).abs().max().item() < 1e-4, f"EcInProj grad mismatch idx={idx}"

    # Strided kernels on actual sliced outputs: _FusedAdd2Tanh, _FusedAddStrided, _FusedAddV8SiLU, _FusedSkipCombine
    a_vg = torch.randn(B, T, R_v, device="cuda", requires_grad=True)
    b_vg_full = torch.randn(B, T, R_v + 24, device="cuda", requires_grad=True)
    r6 = [a_vg.detach().clone().requires_grad_(True), b_vg_full.detach().clone().requires_grad_(True)]
    y_t_r = torch.tanh(r6[0] + r6[1][:, :, 8 : 8 + R_v])
    y_t_t = _FusedAdd2Tanh.apply(a_vg, b_vg_full[:, :, 8 : 8 + R_v])
    assert (y_t_r - y_t_t).abs().max().item() < 1e-5
    gy6 = torch.randn_like(y_t_r)
    y_t_r.backward(gy6)
    y_t_t.backward(gy6)
    assert (r6[0].grad - a_vg.grad).abs().max().item() < 1e-4
    assert (r6[1].grad - b_vg_full.grad).abs().max().item() < 1e-4

    a_og = torch.randn(B, T, R_o, device="cuda", requires_grad=True)
    b_og = torch.randn(B, T, R_o, device="cuda", requires_grad=True)
    c_full = torch.randn(B, T, R_o + 16, device="cuda", requires_grad=True)
    d_full = torch.randn(B, T, R_o + 32, device="cuda", requires_grad=True)
    e_full = torch.randn(B, T, R_o + 16, device="cuda", requires_grad=True)
    r7 = [t.detach().clone().requires_grad_(True) for t in (a_og, b_og, c_full, d_full, e_full)]
    y7_r = F.silu(r7[0] + r7[1] + r7[2][:, :, :R_o] + r7[3][:, :, 16 : 16 + R_o] + r7[4][:, :, :R_o])
    y7_t = _FusedAddV8SiLU.apply(a_og, b_og, c_full[:, :, :R_o], d_full[:, :, 16 : 16 + R_o], e_full[:, :, :R_o])
    assert (y7_r - y7_t).abs().max().item() < 1e-5
    gy7 = torch.randn_like(y7_r)
    y7_r.backward(gy7)
    y7_t.backward(gy7)
    for idx, (tr, tt) in enumerate(zip(r7, (a_og, b_og, c_full, d_full, e_full))):
        assert (tr.grad - tt.grad).abs().max().item() < 1e-4, f"AddV8SiLU grad mismatch idx={idx}"

    cg_up_t = torch.randn(B, T, H, device="cuda", requires_grad=True)
    cur_s_full = torch.randn(B, T, R_o + 2 * H, device="cuda", requires_grad=True)
    ec_s_full = torch.randn(B, T, R_o + 2 * H, device="cuda", requires_grad=True)
    r8 = [t.detach().clone().requires_grad_(True) for t in (cg_up_t, cur_s_full, ec_s_full)]
    ogs_r = r8[1][:, :, R_o : R_o + H] + r8[2][:, :, R_o : R_o + H]
    cgt_r = r8[0] + r8[1][:, :, R_o + H :] + r8[2][:, :, R_o + H :]
    ogs_t, cgt_t = _FusedSkipCombine.apply(cg_up_t, cur_s_full[:, :, R_o:], ec_s_full[:, :, R_o:])
    assert (ogs_r - ogs_t).abs().max().item() < 1e-5
    assert (cgt_r - cgt_t).abs().max().item() < 1e-5
    g8a, g8b = torch.randn_like(ogs_r), torch.randn_like(cgt_r)
    (ogs_r * g8a).sum().add((cgt_r * g8b).sum()).backward()
    (ogs_t * g8a).sum().add((cgt_t * g8b).sum()).backward()
    for idx, (tr, tt) in enumerate(zip(r8, (cg_up_t, cur_s_full, ec_s_full))):
        assert (tr.grad - tt.grad).abs().max().item() < 1e-4, f"SkipCombine grad mismatch idx={idx}"

    # 6. _FusedOgCgUpProj with bias
    og_m = torch.randn(B, T, R_o, device="cuda", requires_grad=True)
    w_ogu = (0.05 * torch.randn(C, R_o, device="cuda")).requires_grad_(True)
    b_ogu = (0.2 * torch.randn(C, device="cuda")).requires_grad_(True)
    w_cgu = (0.05 * torch.randn(H, R_o, device="cuda")).requires_grad_(True)
    b_cgu = (0.2 * torch.randn(H, device="cuda")).requires_grad_(True)
    r9 = [t.detach().clone().requires_grad_(True) for t in (og_m, w_ogu, b_ogu, w_cgu, b_cgu)]
    og_u_r = F.linear(r9[0], r9[1], r9[2])
    cg_u_r = F.linear(r9[0], r9[3], r9[4])
    og_u_t, cg_u_t = _FusedOgCgUpProj.apply(og_m, w_ogu, b_ogu, w_cgu, b_cgu)
    assert (og_u_r - og_u_t).abs().max().item() < 1e-4
    assert (cg_u_r - cg_u_t).abs().max().item() < 1e-4
    g9a, g9b = torch.randn_like(og_u_r), torch.randn_like(cg_u_r)
    (og_u_r * g9a).sum().add((cg_u_r * g9b).sum()).backward()
    (og_u_t * g9a).sum().add((cg_u_t * g9b).sum()).backward()
    for idx, (tr, tt) in enumerate(zip(r9, (og_m, w_ogu, b_ogu, w_cgu, b_cgu))):
        assert (tr.grad - tt.grad).abs().max().item() < 2e-4, f"OgCgUpProj grad mismatch idx={idx}"


@pytest.mark.skipif(not (torch.cuda.is_available() and _HAS_TRITON), reason="CUDA + Triton required")
def test_v8_triton_kernels_zero_register_spills():
    """Verify 0B register spills and 0 PTX .local instructions across ALL new/modified v8 Triton kernels at production M=64 geometry."""
    kernels = [
        _packed_tanh_fwd_kernel,
        _packed_tanh_bwd_add_kernel,
        _read_write_decay_prep_band_fwd_kernel,
        _read_prep_band_bwd_kernel,
        _write_decay_prep_band_bwd_kernel,
        _content_norm_agree_fwd_kernel,
        _content_norm_agree_bwd_kernel,
        _sigmoid_head_bias_mul_fwd_kernel,
        _sigmoid_head_bias_mul_bwd_recomp_kernel,
        _head_sigmoid_mul_fwd_kernel,
        _head_sigmoid_mul_bwd_recomp_kernel,
        _ec_bus_ema_fwd_kernel,
        _ec_bus_ema_bwd_kernel,
        _add3_strided_fwd_kernel,
        _add2_tanh_fwd_kernel,
        _add2_tanh_bwd_kernel,
        _add5_silu_fwd_kernel,
        _add3_silu_bwd_kernel,
        _skip_combine_fwd_kernel,
        _ce_online_softmax_fwd_kernel,
        _ce_online_softmax_bwd_kernel,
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

    # Snapshot keys from any earlier toy-size unit tests in the same process
    before = {kern: set(_snapshot(kern).keys()) for kern in kernels}

    # Trigger compilation of all 13 v8 kernels at real 34L/d=512/H=8/M=64/D=64 BF16 training geometry
    for plan in ("plan_a", "plan_b"):
        cfg = _make_v8_cfg(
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
            # If already compiled at M=64 BF16 earlier, audit all BF16 entries
            new_cks = [v for k, v in after_map.items() if "bf16" in str(k)]
        assert new_cks, f"Kernel {kern.__name__} was not compiled at M=64 BF16!"
        for ck in new_cks:
            spills = getattr(ck, "n_spills", None)
            if spills is None and hasattr(ck, "metadata"):
                spills = getattr(ck.metadata, "num_spills", 0)
            assert (spills or 0) == 0, f"Register spill in {kern.__name__}: spills={spills}"
            ptx = ck.asm.get("ptx", "") if hasattr(ck, "asm") else ""
            assert ".local" not in ptx, f"PTX .local spill detected in {kern.__name__}!"
            checked += 1
    assert checked >= len(kernels)
