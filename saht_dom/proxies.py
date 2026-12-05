"""
Strictly label-free online epistemic proxies, three-state stopping gate,
and split-conformal RUL prediction intervals for SAHT-DOM.
"""
from __future__ import annotations

from typing import Literal, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

StopState = Literal["CONTINUE", "STOP_SATURATED", "STOP_BUDGET", "STOP_EXHAUSTED"]


def strict_visible_recon_residual(
    rec_pred: torch.Tensor,
    vis_target: torch.Tensor,
    vis_mask: torch.Tensor,
    healthy_prior_mu: torch.Tensor,
    prior_weight: float = 0.35,
) -> torch.Tensor:
    """
    Strictly Eq. (10) visible-only + frozen-healthy-prior spectral residual:
      - `vis_mask` is 1.0 ONLY on currently observed channels/operators, 0.0 elsewhere.
      - Unobserved entries in `vis_target` are multiplied by 0.0 and NEVER accessed;
        masked slots are scored strictly against the frozen training-fold healthy prior.
    """
    vm = vis_mask.float()
    if vm.ndim == 1:
        vm = vm.unsqueeze(0)
    prior = healthy_prior_mu.unsqueeze(0) if healthy_prior_mu.ndim == 1 else healthy_prior_mu
    n_vis = vm.sum(dim=-1).clamp(min=1.0)
    n_msk = (1.0 - vm).sum(dim=-1)
    vis_err = (vm * ((rec_pred - vis_target) ** 2)).sum(dim=-1) / n_vis
    msk_err = ((1.0 - vm) * ((rec_pred - prior) ** 2)).sum(dim=-1) / (n_msk + 1.0)
    return vis_err + prior_weight * msk_err


def single_pass_headbank_mc(
    model: nn.Module,
    z_frozen: torch.Tensor,
    main_out: torch.Tensor,
    task: Literal["classification", "rul"] = "classification",
    n_mc: int = 20,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Single-pass encoder + 20-pass stochastic HeadBank MC epistemic evaluation.

    Runs the encoder ONCE in eval mode to obtain frozen embedding `z_frozen`, then
    activates dropout ONLY on `model.head_bank` for `n_mc` fast passes.
    """
    model.head_bank.train()
    n_heads = len(model.head_bank)
    with torch.no_grad():
        if task == "classification":
            samples = [
                F.softmax(0.35 * main_out + 0.65 * model.head_bank[k % n_heads](z_frozen), dim=-1)
                for k in range(n_mc)
            ]
            stacked = torch.stack(samples, dim=0)
            mean_pred = stacked.mean(dim=0)
            dispersion = stacked.var(dim=0).sum(dim=-1)
        else:
            samples = [
                0.50 * main_out + 0.50 * torch.sigmoid(model.head_bank[k % n_heads](z_frozen).squeeze(-1))
                for k in range(n_mc)
            ]
            stacked = torch.stack(samples, dim=0)
            mean_pred = stacked.mean(dim=0)
            dispersion = stacked.var(dim=0)
    model.head_bank.eval()
    return mean_pred, dispersion


def evaluate_three_state_gate(
    l_rec: float,
    sigma2: float,
    rho_star: float,
    tau_star: float,
    current_cost: float,
    budget_max: float,
    has_remaining_actions: bool,
    step: int,
    max_steps: int,
) -> StopState:
    """Validation-calibrated three-state dual stopping gate."""
    if (l_rec <= rho_star) and (sigma2 <= tau_star):
        return "STOP_SATURATED"
    if current_cost >= budget_max - 1e-9:
        return "STOP_BUDGET"
    if (not has_remaining_actions) or (step >= max_steps):
        return "STOP_EXHAUSTED"
    return "CONTINUE"


def conformal_rul_interval(
    val_preds: np.ndarray,
    val_targets: np.ndarray,
    test_preds: np.ndarray,
    alpha: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Split-conformal 100*(1 - alpha)% RUL prediction interval calibrated strictly on validation units."""
    resid = np.abs(val_preds - val_targets)
    n_va = len(resid)
    q_level = min((1.0 - alpha) * (1.0 + 1.0 / max(n_va, 1)), 1.0)
    q_hat = float(np.quantile(resid, q_level))
    lo = np.clip(test_preds - q_hat, 0.0, 1.0)
    hi = np.clip(test_preds + q_hat, 0.0, 1.0)
    return lo, hi, q_hat


def causal_monotone_filter(preds: np.ndarray, unit_ids: np.ndarray, alpha: float = 0.50, max_rev: float = 0.015) -> np.ndarray:
    """Strictly causal exponentially smoothed monotone RUL filter per physical asset."""
    out = np.zeros_like(preds, dtype=np.float32)
    for uid in dict.fromkeys(unit_ids):
        idx = np.where(unit_ids == uid)[0]
        cur = float(preds[idx[0]])
        out[idx[0]] = cur
        for j in range(1, len(idx)):
            nxt = (1.0 - alpha) * cur + alpha * float(preds[idx[j]])
            cur = min(cur + max_rev, max(0.0, nxt))
            out[idx[j]] = cur
    return out
