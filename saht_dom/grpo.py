"""
Label-free Group Relative Policy Optimization (GRPO) with hard action masking
over Self-Supervised Value of Information (SS-VoI) rewards.
"""
from __future__ import annotations

from typing import Callable, Dict, Tuple

import numpy as np
import torch

from .models import MetaGRPOPolicy


def train_label_free_grpo(
    state_cache: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]],
    init_state: Tuple[int, int],
    n_actions: int,
    apply_action_fn: Callable[[int, int, int], Tuple[int, int]],
    valid_mask_fn: Callable[[int, int, bool], np.ndarray],
    state_mmac_fn: Callable[[int, int], float],
    state_vec_fn: Callable,
    sig_ref: float,
    erec_ref: float,
    tau_sig: float,
    tau_erec: float,
    cost_lambda: float = 0.40,
    group_size: int = 8,
    max_steps: int = 4,
    episodes: int = 200,
    batch_size: int = 32,
    lr: float = 4e-3,
    seed: int = 0,
) -> MetaGRPOPolicy:
    """
    Optimize a 9-dimensional MetaGRPOPolicy using strictly label-free SS-VoI rewards:
      r_t = Delta(sigma_tilde^2) + 0.45 * Delta(L_rec_tilde) - cost_lambda * Delta(MMAC).
    Reads ZERO fault labels and ZERO RUL targets.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    pol = MetaGRPOPolicy(state_dim=9, n_actions=n_actions)
    opt = torch.optim.Adam(pol.parameters(), lr=lr)

    st_list = sorted(state_cache.keys())
    st2i = {s: k for k, s in enumerate(st_list)}
    S = len(st_list)
    N = len(state_cache[init_state][0])
    B = min(batch_size, N)

    P_tab = np.stack([state_cache[s][0] for s in st_list])
    S2_tab = np.stack([state_cache[s][1] for s in st_list])
    ER_tab = np.stack([state_cache[s][2] for s in st_list])
    MM_tab = np.array([state_mmac_fn(c, o) for c, o in st_list], dtype=np.float32)

    NEXT_ST = np.zeros((S, n_actions), dtype=np.int64)
    VMASK = np.zeros((S, 2, n_actions), dtype=bool)
    for k, (c, o) in enumerate(st_list):
        for a in range(n_actions):
            NEXT_ST[k, a] = st2i.get(apply_action_fn(c, o, a), k)
        for cs in (0, 1):
            VMASK[k, cs] = valid_mask_fn(c, o, bool(cs))
    init_si = st2i[init_state]

    for _ in range(episodes):
        wb = np.random.choice(N, size=B, replace=False)
        wi = np.repeat(wb, group_size)
        M = len(wi)
        si = np.full(M, init_si, dtype=np.int64)
        alive = np.ones(M, dtype=bool)
        last_gain = np.zeros(M, dtype=np.float32)
        tot_r = np.zeros(M, dtype=np.float32)
        tot_lp = torch.zeros(M, dtype=torch.float32)

        for step in range(max_steps):
            if not np.any(alive):
                break
            pred_cur = P_tab[si, wi]
            s2_cur = S2_tab[si, wi]
            er_cur = ER_tab[si, wi]
            can_stop = (((s2_cur <= tau_sig) & (er_cur <= tau_erec)) | (step == max_steps - 1)).astype(np.int64)
            sv = state_vec_fn(pred_cur, s2_cur, er_cur, si, step, max_steps, last_gain, sig_ref, erec_ref)
            logits = pol(torch.from_numpy(sv)).masked_fill(~torch.from_numpy(VMASK[si, can_stop]), -1e9)
            dist = torch.distributions.Categorical(logits=logits)
            acts = dist.sample()
            tot_lp = tot_lp + dist.log_prob(acts) * torch.from_numpy(alive.astype(np.float32))
            anp = acts.numpy()
            cont = alive & (anp != 0)
            if np.any(cont):
                nsi = NEXT_ST[si[cont], anp[cont]]
                gain = (
                    (s2_cur[cont] - S2_tab[nsi, wi[cont]]) / (sig_ref + 1e-8)
                    + 0.45 * (er_cur[cont] - ER_tab[nsi, wi[cont]]) / (erec_ref + 1e-8)
                )
                tot_r[cont] += gain - cost_lambda * (MM_tab[nsi] - MM_tab[si[cont]])
                last_gain[cont] = gain
                si[cont] = nsi
            alive = cont

        rm = tot_r.reshape(B, group_size)
        adv = ((rm - rm.mean(axis=1, keepdims=True)) / (rm.std(axis=1, keepdims=True) + 1e-6)).reshape(-1)
        loss = -(tot_lp * torch.from_numpy(adv.astype(np.float32))).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    pol.eval()
    return pol
