#!/usr/bin/env python3
"""
Minimal end-to-end demonstration of the SAHT-DOM closed-loop inference pipeline
on synthetic multi-channel rotating-machinery waveforms (zero external data required).
"""
from __future__ import annotations

import numpy as np
import torch

from saht_dom import (
    PLEGatedEncoder,
    ActivePoolCausalGRU,
    compute_broadband_fft,
    compute_fast_ees_cpw,
    compute_parks_vector_mcsa,
    causal_health_index_and_fpt,
    empirical_bayes_wiener_rul,
    strict_visible_recon_residual,
    single_pass_headbank_mc,
    evaluate_three_state_gate,
)
from saht_dom.baselines import count_model_mmac


def demo_diagnosis_step():
    rng = np.random.RandomState(7)
    fs = 64000.0
    shaft_hz = 25.0
    t = np.arange(8192) / fs
    vib = 0.2 * np.sin(2 * np.pi * shaft_hz * t) + 0.05 * rng.randn(len(t))
    iu = np.sin(2 * np.pi * 4 * shaft_hz * t) + 0.02 * rng.randn(len(t))
    iv = np.sin(2 * np.pi * 4 * shaft_hz * t - 2 * np.pi / 3) + 0.02 * rng.randn(len(t))

    fft_base = compute_broadband_fft(vib, fs=fs, n_bins=16)
    ees_cpw = compute_fast_ees_cpw(vib, fs=fs, shaft_hz=shaft_hz)
    mcsa = compute_parks_vector_mcsa(iu, iv, fs=fs, shaft_hz=shaft_hz, pole_pairs=4)

    enc = PLEGatedEncoder(d_feat=251, d_ind=7, recon_dim=32, n_cls=3).eval()
    x_feat = torch.randn(1, 251)
    x_ind = torch.tensor([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]])
    vis_mask = torch.zeros(32); vis_mask[:10] = 1.0
    healthy_prior = torch.zeros(32)

    with torch.no_grad():
        logits, rec, z = enc(x_feat, x_ind)
        e_rec = strict_visible_recon_residual(rec, torch.zeros(1, 32), vis_mask, healthy_prior)
    p_mean, sigma2 = single_pass_headbank_mc(enc, z, logits, task="classification", n_mc=20)
    stop_state = evaluate_three_state_gate(
        l_rec=float(e_rec.item()), sigma2=float(sigma2.item()),
        rho_star=0.5, tau_star=0.2, current_cost=0.4, budget_max=2.3,
        has_remaining_actions=True, step=1, max_steps=4,
    )
    print(f"[Diagnosis Demo] FFT={fft_base.shape}, EES={ees_cpw['ees_mean'].shape}, Park={mcsa.shape}")
    print(f"  -> probs={p_mean[0].numpy().round(3)}, sigma2={float(sigma2):.4f}, e_rec={float(e_rec):.4f}, gate={stop_state}")


def demo_rul_step():
    rng = np.random.RandomState(11)
    T = 120
    rms = np.ones((T, 3)) + 0.03 * rng.randn(T, 3)
    rms[50:, 0] += np.linspace(0, 4.5, T - 50)
    rms[60:, 2] += np.linspace(0, 6.0, T - 60)
    hi_mono, fpt = causal_health_index_and_fpt(rms, rms * 2.2, rms * 0.9, n_h=10)
    r_eb = empirical_bayes_wiener_rul(hi_mono.max(axis=1), np.arange(T, dtype=np.float32), fpt, hi_fail=2.2, gamma=1.1)

    net = ActivePoolCausalGRU(in_dim=52, recon_dim=24).eval()
    mmac = count_model_mmac(net, torch.zeros(1, 16, 52))
    x_seq = torch.randn(1, 16, 52)
    with torch.no_grad():
        yl, _, rec, z = net(x_seq)
    y_mean, s2 = single_pass_headbank_mc(net, z, yl, task="rul", n_mc=20)
    print(f"[RUL Demo] causal FPT={fpt}/{T}, EB-Wiener RUL(end)={r_eb[-1]:.3f}, Neural RUL={float(y_mean):.3f}, sigma2={float(s2):.5f}, Encoder={mmac:.4f} MMAC")


if __name__ == "__main__":
    demo_diagnosis_step()
    demo_rul_step()
