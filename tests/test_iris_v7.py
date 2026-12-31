"""Comprehensive unit, parity, causality, cache, optimizer & zero-spill Triton tests for Iris-1C-v7."""
from __future__ import annotations

import math
import pytest
import torch
from torch.nn import functional as F

from models import IrisConfig, IrisForCausalLM
from models.utils.causalKernelMixer import (
    _FusedHistoryOutProjCoord,
    _FusedReadWriteDecayPrepBand,
    _HAS_TRITON,
)
from training import core


def _make_v6_cfg(n_layer: int = 3, hidden: int = 128, heads: int = 8, slots: int = 16, **kw) -> IrisConfig:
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
        ffn_taper_ratio=0.5,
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
    )
    base.update(kw)
    return IrisConfig(**base)


def _make_v7_cfg(mode: str = "head", **kw) -> IrisConfig:
    return _make_v6_cfg(
        use_coord_content_gate=True,
        coord_content_gate_mode=mode,
        use_dual_key_softerase=True,
        **kw,
    )


def test_v7_config_defaults_and_validation():
    cfg = _make_v6_cfg()
    assert cfg.use_coord_content_gate is False
    assert cfg.coord_content_gate_mode == "head"
    assert cfg.use_dual_key_softerase is False

    with pytest.raises(ValueError):
        _make_v6_cfg(coord_content_gate_mode="invalid")
    with pytest.raises(ValueError):
        _make_v6_cfg(use_coord_content_gate=True, use_state_aware_out_gate=False)
    with pytest.raises(ValueError):
        _make_v6_cfg(use_dual_key_softerase=True, use_content_aware_write_erase=False)
    with pytest.raises(ValueError):
        _make_v6_cfg(use_dual_key_softerase=True, use_h47_sparse_coupled_erase=False)


def test_v7_backward_compat_default_off():
    """With all v7 flags False (default), model matches v6 config and has zero v7 parameters."""
    cfg = _make_v6_cfg()
    torch.manual_seed(42)
    m = IrisForCausalLM(cfg).eval()
    names = [n for n, _ in m.named_parameters()]
    assert not any("content_norm_weight" in n or "content_gate_up" in n for n in names)
    assert not any("write_strength_key_proj" in n or "erase_key_proj" in n for n in names)
    assert m.block[0].mixer.causal_split_projection.erase_proj is not None
    assert m.block[0].mixer.replenish_scale_h47 is not None

    x = torch.randint(0, cfg.vocab_size, (2, 16))
    with torch.no_grad():
        logits = m(x).logits
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("mode", ["head", "channel"])
def test_v7_strict_causality_and_cache_cpu(mode: str):
    cfg = _make_v7_cfg(mode=mode, n_layer=3)
    torch.manual_seed(123)
    m = IrisForCausalLM(cfg).eval()

    x1 = torch.randint(0, cfg.vocab_size, (2, 16))
    x2 = x1.clone()
    x2[:, 7:] = (x2[:, 7:] + 13) % cfg.vocab_size

    with torch.no_grad():
        y1 = m(x1).logits
        y2 = m(x2).logits
        # Strict causality: tokens >= 7 must not affect positions 0..6
        diff_prefix = (y1[:, :7] - y2[:, :7]).abs().max().item()
        assert diff_prefix == 0.0, f"Causality violation ({mode}): {diff_prefix}"

        # Incremental use_cache=True equivalence vs full forward
        past = None
        step_logits = []
        for t in range(x1.size(1)):
            out = m(x1[:, t : t + 1], past_key_values=past, use_cache=True)
            step_logits.append(out.logits)
            past = out.past_key_values
        y_inc = torch.cat(step_logits, dim=1)
        max_cache_err = (y1 - y_inc).abs().max().item()
        assert max_cache_err < 1e-4, f"Cache mismatch ({mode}): {max_cache_err}"


@pytest.mark.parametrize("mode", ["head", "channel"])
def test_v7_l0_zero_erase_init_and_optimizer_coverage(mode: str):
    cfg = _make_v7_cfg(mode=mode, n_layer=3)
    torch.manual_seed(2027)
    m = IrisForCausalLM(cfg)

    # L0 zero-erase guard
    assert m.block[0].mixer.causal_split_projection.erase_proj is None
    assert m.block[0].mixer.causal_split_projection.erase_key_proj is None
    assert m.block[0].mixer.replenish_scale_h47 is None
    assert m.block[0].mixer.causal_split_projection.write_strength_key_proj is not None

    # L >= 1 dual key + erase present
    for l in (1, 2):
        csp = m.block[l].mixer.causal_split_projection
        assert csp.erase_proj is not None
        assert csp.erase_key_proj is not None
        assert m.block[l].mixer.replenish_scale_h47 is not None
        assert torch.allclose(csp.erase_proj.bias, torch.full_like(csp.erase_proj.bias, -0.1))
        assert torch.allclose(csp.write_strength_key_proj.weight, torch.zeros_like(csp.write_strength_key_proj.weight))
        assert torch.allclose(csp.erase_key_proj.weight, torch.zeros_like(csp.erase_key_proj.weight))

    # Content norm & gate init preserved past zero-bias loop
    for blk in m.block:
        assert torch.allclose(blk.mixer.content_norm_weight, torch.ones_like(blk.mixer.content_norm_weight))
        assert torch.allclose(blk.mixer.content_gate_up.bias, torch.full_like(blk.mixer.content_gate_up.bias, 0.5))

    # Optimizer routing check (content_gate_up.weight -> hidden_muon; content_norm_weight -> adamw)
    policy = dict(
        optimizer=dict(learning_rate=2e-3, weight_decay=0.1, momentum=0.95, nesterov=True, ns_steps=5, beta1=0.9, beta2=0.95, epsilon=1e-8),
        hidden_lr_multiplier=2.0,
    )
    opt = core.make_optimizer(m, policy)
    muon_ids = {id(p) for g in opt.param_groups if g.get("use_muon") for p in g["params"]}
    adam_ids = {id(p) for g in opt.param_groups if not g.get("use_muon") for p in g["params"]}
    for blk in m.block:
        assert id(blk.mixer.content_gate_up.weight) in muon_ids
        assert id(blk.mixer.content_gate_up.bias) in adam_ids
        assert id(blk.mixer.content_norm_weight) in adam_ids
        assert id(blk.mixer.causal_split_projection.write_strength_key_proj.weight) in muon_ids
        if blk.mixer.causal_split_projection.erase_key_proj is not None:
            assert id(blk.mixer.causal_split_projection.erase_key_proj.weight) in muon_ids

    # 1-step forward + backward + CountedMuon.step() verifies 100% parameter gradient coverage
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    opt.zero_grad(set_to_none=True)
    loss = m(x, labels=y).loss
    assert math.isfinite(loss.item())
    loss.backward()
    for name, p in m.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Missing grad on {name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"
    opt.step()


@pytest.mark.skipif(not (torch.cuda.is_available() and _HAS_TRITON), reason="CUDA + Triton required")
@pytest.mark.parametrize("mode", ["head", "channel"])
def test_v7_cuda_fused_vs_cpu_reference_parity(mode: str):
    """Verify full Iris-1C-v7 CUDA fused fast path matches CPU FP32 reference in BOTH forward & backward."""
    cfg = _make_v7_cfg(mode=mode, n_layer=3, hidden=128, heads=8, slots=16)
    torch.manual_seed(77)
    m_cpu = IrisForCausalLM(cfg).float()
    m_gpu = IrisForCausalLM(cfg).float().cuda()
    m_gpu.load_state_dict(m_cpu.state_dict())

    # Perturb zero-initialized weights so every dual-key & state-aware path is actively exercised
    with torch.no_grad():
        torch.manual_seed(99)
        for blk_c, blk_g in zip(m_cpu.block, m_gpu.block):
            for attr in ("write_strength_proj", "write_strength_key_proj", "erase_proj", "erase_key_proj"):
                lc = getattr(blk_c.mixer.causal_split_projection, attr)
                lg = getattr(blk_g.mixer.causal_split_projection, attr)
                if lc is not None:
                    lc.weight.normal_(0.0, 0.1)
                    lg.weight.copy_(lc.weight)
                    if lc.bias is not None:
                        lc.bias.normal_(0.0, 0.2)
                        lg.bias.copy_(lc.bias)
            blk_c.mixer.out_proj.weight.normal_(0.0, 0.05)
            blk_g.mixer.out_proj.weight.copy_(blk_c.mixer.out_proj.weight)
            blk_c.mixer.history_proj.weight.normal_(0.0, 0.05)
            blk_g.mixer.history_proj.weight.copy_(blk_c.mixer.history_proj.weight)
            blk_c.mixer.state_energy_proj.weight.normal_(0.0, 0.1)
            blk_g.mixer.state_energy_proj.weight.copy_(blk_c.mixer.state_energy_proj.weight)
            blk_c.mixer.state_gate_w.normal_(0.0, 0.1)
            blk_g.mixer.state_gate_w.copy_(blk_c.mixer.state_gate_w)
            blk_c.mixer.dc_proj_short.weight.normal_(0.0, 0.1)
            blk_g.mixer.dc_proj_short.weight.copy_(blk_c.mixer.dc_proj_short.weight)

    x_cpu = torch.randint(0, cfg.vocab_size, (2, 32))
    y_cpu = torch.randint(0, cfg.vocab_size, (2, 32))
    x_gpu, y_gpu = x_cpu.cuda(), y_cpu.cuda()

    with torch.no_grad():
        logits_c = m_cpu(x_cpu).logits
        logits_g = m_gpu(x_gpu).logits
        fwd_err = (logits_c - logits_g.cpu()).abs().max().item()
        assert fwd_err < 1e-4, f"CUDA fused vs CPU fwd mismatch ({mode}): {fwd_err}"

    out_c = m_cpu(x_cpu, labels=y_cpu)
    out_g = m_gpu(x_gpu, labels=y_gpu)
    loss_err = abs(out_c.loss.item() - out_g.loss.item())
    assert loss_err < 1e-4, f"CUDA fused vs CPU loss mismatch ({mode}): {loss_err}"

    out_c.loss.backward()
    out_g.loss.backward()
    worst_name, worst_err = "", 0.0
    for (nc, pc), (ng, pg) in zip(m_cpu.named_parameters(), m_gpu.named_parameters()):
        assert nc == ng
        err = (pc.grad - pg.grad.cpu()).abs().max().item()
        if err > worst_err:
            worst_err, worst_name = err, nc
    assert worst_err < 1e-3, f"CUDA fused vs CPU grad mismatch ({mode}) on {worst_name}: {worst_err}"

    # Also check CUDA use_cache=True incremental equivalence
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
        assert cache_err < 1e-4, f"CUDA cache mismatch ({mode}): {cache_err}"


@pytest.mark.skipif(not (torch.cuda.is_available() and _HAS_TRITON), reason="CUDA + Triton required")
@pytest.mark.parametrize("is_head_gate", [True, False])
def test_v7_coord_content_kernel_grad_parity(is_head_gate: bool):
    """Exact FP32 forward & backward parity for _FusedHistoryOutProjCoord."""
    torch.manual_seed(314)
    B, T, H, D = 2, 24, 8, 64
    C = H * D
    og = torch.randn(B, T, C, device="cuda", requires_grad=True)
    ns = torch.randn(B, T, H, D, device="cuda", requires_grad=True)
    ctx_in = torch.randn(B, T, H, D, device="cuda", requires_grad=True)
    cg = torch.randn(B, T, H if is_head_gate else C, device="cuda", requires_grad=True)
    cnw = (1.0 + 0.1 * torch.randn(D, device="cuda")).requires_grad_(True)
    wh = (0.05 * torch.randn(C, C, device="cuda")).requires_grad_(True)
    wo = (0.05 * torch.randn(C, C, device="cuda")).requires_grad_(True)
    sh = torch.tensor([1.07], device="cuda", requires_grad=True)
    so = torch.tensor([0.93], device="cuda", requires_grad=True)
    eps = 0.25

    def ref_fn(og_, ns_, ctx_, cg_, cnw_, wh_, wo_, sh_, so_):
        gh = torch.sigmoid(og_) * ns_.flatten(-2)
        u = F.silu(ctx_)
        rstd = torch.rsqrt(u.square().mean(dim=-1, keepdim=True) + eps)
        nc = u * rstd * cnw_
        g = torch.sigmoid(cg_)
        gc = (g.unsqueeze(-1) * nc).flatten(-2) if is_head_gate else (g * nc.flatten(-2))
        return sh_ * F.linear(gh, wh_) + so_ * F.linear(gc, wo_)

    ref_args = [t.detach().clone().requires_grad_(True) for t in (og, ns, ctx_in, cg, cnw, wh, wo, sh, so)]
    y_ref = ref_fn(*ref_args)
    y_tri = _FusedHistoryOutProjCoord.apply(og, ns, ctx_in, cg, cnw, wh, wo, sh, so, eps, is_head_gate)

    assert (y_ref - y_tri).abs().max().item() < 1e-4

    dy = torch.randn_like(y_ref)
    y_ref.backward(dy)
    y_tri.backward(dy)
    names = ("og", "ns", "ctx", "cg", "cnw", "wh", "wo", "sh", "so")
    for nm, tr, tt in zip(names, ref_args, (og, ns, ctx_in, cg, cnw, wh, wo, sh, so)):
        err = (tr.grad - tt.grad).abs().max().item()
        assert err < 2e-4, f"Coord kernel grad mismatch on {nm} (head={is_head_gate}): {err}"


@pytest.mark.skipif(not (torch.cuda.is_available() and _HAS_TRITON), reason="CUDA + Triton required")
@pytest.mark.parametrize(
    "legacy_name,overrides",
    [
        (
            "v3_read_decay",
            dict(
                use_slot_erase=False,
                use_bandsplit_conv=False,
                use_kernel_slot_bias=False,
                use_h47_sparse_coupled_erase=False,
                use_short_dc_scan=False,
                use_state_aware_out_gate=False,
                use_decoupled_residual_stream=False,
                use_content_aware_write_erase=False,
            ),
        ),
        (
            "v4_read_decay_erase",
            dict(
                use_slot_erase=True,
                use_bandsplit_conv=False,
                use_kernel_slot_bias=False,
                use_h47_sparse_coupled_erase=False,
                use_short_dc_scan=False,
                use_state_aware_out_gate=False,
                use_decoupled_residual_stream=False,
                use_content_aware_write_erase=False,
            ),
        ),
        (
            "v5_h47_non_bandsplit",
            dict(
                use_slot_erase=True,
                use_bandsplit_conv=False,
                use_kernel_slot_bias=True,
                use_h47_sparse_coupled_erase=True,
                use_short_dc_scan=False,
                use_state_aware_out_gate=False,
                use_decoupled_residual_stream=False,
                use_content_aware_write_erase=False,
            ),
        ),
    ],
)
def test_v7_legacy_cuda_fwd_bwd_backward_compat(legacy_name: str, overrides: dict):
    """Regression guard: legacy v3/v4/non-bandsplit v5 CUDA fwd+bwd must stay intact and match CPU FP32."""
    cfg = _make_v6_cfg(n_layer=2, hidden=128, heads=8, slots=16, **overrides)
    torch.manual_seed(55)
    m_cpu = IrisForCausalLM(cfg).float()
    m_gpu = IrisForCausalLM(cfg).float().cuda()
    m_gpu.load_state_dict(m_cpu.state_dict())
    x_c = torch.randint(0, cfg.vocab_size, (2, 24))
    y_c = torch.randint(0, cfg.vocab_size, (2, 24))
    out_c = m_cpu(x_c, labels=y_c)
    out_g = m_gpu(x_c.cuda(), labels=y_c.cuda())
    assert abs(out_c.loss.item() - out_g.loss.item()) < 1e-4, f"{legacy_name} loss mismatch"
    out_c.loss.backward()
    out_g.loss.backward()
    worst = max((pc.grad - pg.grad.cpu()).abs().max().item() for pc, pg in zip(m_cpu.parameters(), m_gpu.parameters()))
    assert worst < 1e-3, f"{legacy_name} grad mismatch: {worst}"
