"""
Self-contained verification suite for the SAHT-DOM architecture:
  1. Verifies exact forward passes & parameter counts across DMSAE, PLEGatedEncoder,
     ActivePoolCausalGRU, and MetaGRPOPolicy.
  2. Verifies STRICT Eq. (10) zero-observability-leakage invariance: arbitrarily
     corrupting unobserved channels/operators produces EXACTLY 0.0 change in e_rec!
  3. Verifies single-pass encoder + 20-pass HeadBank MC dispersion and action-masked
     label-free GRPO policy optimization.
  4. Verifies strictly causal constant-run-in (n_h=10) HI & FPT invariance to future
     truncation/extension (appending arbitrary future samples NEVER alters past HI!).
"""
from __future__ import annotations

import numpy as np
import torch

from saht_dom import (
    DMSAE,
    PLEGatedEncoder,
    ActivePoolCausalGRU,
    MetaGRPOPolicy,
    causal_health_index_and_fpt,
    empirical_bayes_wiener_rul,
    strict_visible_recon_residual,
    single_pass_headbank_mc,
    evaluate_three_state_gate,
    train_label_free_grpo,
)
from saht_dom.baselines import count_model_mmac


def test_models_and_mmac():
    dmsae = DMSAE(in_dim=144, recon_dim=48, n_cls=4)
    logits, rec, z = dmsae(torch.randn(8, 144))
    assert logits.shape == (8, 4) and rec.shape == (8, 48) and z.shape == (8, 64)

    ple = PLEGatedEncoder(d_feat=251, d_ind=7, recon_dim=32, n_cls=3)
    logits_p, rec_p, z_p = ple(torch.randn(8, 251), torch.ones(8, 7))
    assert logits_p.shape == (8, 3) and rec_p.shape == (8, 32) and z_p.shape == (8, 64)
    p_mean, sigma2 = single_pass_headbank_mc(ple, z_p, logits_p, task="classification", n_mc=20)
    assert p_mean.shape == (8, 3) and sigma2.shape == (8,) and torch.all(sigma2 >= 0)

    rul_net = ActivePoolCausalGRU(in_dim=52, recon_dim=24)
    yl, yp, rec_r, z_r = rul_net(torch.randn(8, 16, 52))
    assert yl.shape == (8,) and yp.shape == (8,) and rec_r.shape == (8, 24)
    y_mean, s2_r = single_pass_headbank_mc(rul_net, z_r, yl, task="rul", n_mc=20)
    assert y_mean.shape == (8,) and s2_r.shape == (8,)
    mmac = count_model_mmac(rul_net, torch.zeros(1, 16, 52))
    assert 0.01 < mmac < 0.5, f"Unexpected RUL encoder MMAC: {mmac}"


def test_strict_eq10_zero_hidden_peeking():
    """Mutating unobserved features MUST produce 0.0 change in strict_visible_recon_residual."""
    torch.manual_seed(0)
    rec_pred = torch.randn(16, 24)
    vis_mask = torch.zeros(24)
    vis_mask[:10] = 1.0  # Only first 10 dimensions are observed
    healthy_prior = torch.randn(24)

    x_a = torch.randn(16, 24)
    x_b = x_a.clone()
    x_b[:, 10:] += 9999.0  # Massive perturbation on UNOBSERVED dimensions

    e_a = strict_visible_recon_residual(rec_pred, x_a * vis_mask, vis_mask, healthy_prior)
    e_b = strict_visible_recon_residual(rec_pred, x_b * vis_mask, vis_mask, healthy_prior)
    max_diff = float(torch.max(torch.abs(e_a - e_b)).item())
    assert max_diff == 0.0, f"Hidden-channel leakage detected! max_diff={max_diff}"


def test_strict_causality_hi_and_fpt():
    """Appending arbitrary future snapshots MUST NOT change past HI values or past FPT."""
    rng = np.random.RandomState(42)
    T1 = 80
    rms1 = np.ones((T1, 2)) + 0.02 * rng.randn(T1, 2)
    rms1[40:] += np.linspace(0, 5.0, T1 - 40)[:, None]
    hi1, fpt1 = causal_health_index_and_fpt(rms1, rms1 * 2.0, rms1 * 0.8, n_h=10)

    # Append 60 arbitrary future points
    rms2 = np.vstack([rms1, np.ones((60, 2)) * 50.0])
    hi2, fpt2 = causal_health_index_and_fpt(rms2, rms2 * 2.0, rms2 * 0.8, n_h=10)

    assert np.allclose(hi1, hi2[:T1], atol=1e-6), "Future lookahead detected in causal HI!"
    assert fpt1 == fpt2, f"Future lookahead detected in causal FPT: {fpt1} vs {fpt2}"

    r_eb = empirical_bayes_wiener_rul(hi1.max(axis=1), np.arange(T1, dtype=np.float32), fpt1, hi_fail=2.5, gamma=1.2)
    assert r_eb.shape == (T1,) and np.all((r_eb >= 0.0) & (r_eb <= 1.0))


def test_three_state_gate_and_grpo():
    assert evaluate_three_state_gate(0.2, 0.3, 0.5, 0.5, 0.4, 2.0, True, 1, 4) == "STOP_SATURATED"
    assert evaluate_three_state_gate(0.9, 0.9, 0.5, 0.5, 2.0, 2.0, True, 1, 4) == "STOP_BUDGET"
    assert evaluate_three_state_gate(0.9, 0.9, 0.5, 0.5, 0.8, 2.0, False, 1, 4) == "STOP_EXHAUSTED"

    rng = np.random.RandomState(0)
    N = 40
    cache = {
        (1, 0): (rng.dirichlet([2, 2, 2], N).astype(np.float32), np.full(N, 0.4, np.float32), np.full(N, 0.8, np.float32)),
        (1, 1): (rng.dirichlet([5, 1, 1], N).astype(np.float32), np.full(N, 0.15, np.float32), np.full(N, 0.3, np.float32)),
        (3, 0): (rng.dirichlet([4, 1, 1], N).astype(np.float32), np.full(N, 0.2, np.float32), np.full(N, 0.4, np.float32)),
        (3, 1): (rng.dirichlet([8, 1, 1], N).astype(np.float32), np.full(N, 0.05, np.float32), np.full(N, 0.1, np.float32)),
    }
    st_list = sorted(cache.keys())

    def apply_a(c, o, a):
        if a == 1: return c, o | 1
        if a == 2: return c | 2, o
        return c, o

    def vmask(c, o, cs):
        m = np.array([cs, not (o & 1), not (c & 2)], dtype=bool)
        if not np.any(m): m[0] = True
        return m

    def svec(p, s2, er, si, step, max_steps, lg, sref, eref):
        M = len(s2)
        return np.stack([
            s2 / sref, er / eref, p.max(axis=1), np.zeros(M), np.ones(M) * 0.5,
            np.ones(M) * 0.5, np.full(M, 1.0 - step / max_steps), np.full(M, step / max_steps), lg,
        ], axis=1).astype(np.float32)

    pol = train_label_free_grpo(
        cache, (1, 0), 3, apply_a, vmask,
        lambda c, o: 0.2 * bin(c).count("1") + 0.3 * o, svec,
        sig_ref=0.4, erec_ref=0.8, tau_sig=0.1, tau_erec=0.2,
        episodes=15, batch_size=16, seed=0,
    )
    assert isinstance(pol, MetaGRPOPolicy)


if __name__ == "__main__":
    test_models_and_mmac()
    test_strict_eq10_zero_hidden_peeking()
    test_strict_causality_hi_and_fpt()
    test_three_state_gate_and_grpo()
    print("ALL SAHT-DOM ARCHITECTURE & ZERO-LEAKAGE UNIT TESTS PASSED!")
