"""
SAHT-DOM lightweight PyTorch representation encoders, epistemic HeadBanks,
and the 9-dimensional topology-agnostic Meta-GRPO controller.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PLEThresholdStem(nn.Module):
    """
    Lightweight Piecewise-Linear Embedding (PLE) threshold stem:
    expands each scalar physics SNR/ratio feature x into [x, ReLU(x - b1), ReLU(x - b2)]
    strictly on observed non-zero entries while preserving zero-masks on unobserved blocks.
    """

    def __init__(self, d_feat: int, d_hid: int, drop: float = 0.22):
        super().__init__()
        self.b1 = nn.Parameter(torch.full((d_feat,), -0.3))
        self.b2 = nn.Parameter(torch.full((d_feat,), 0.8))
        self.proj = nn.Linear(d_feat * 3, d_hid)
        self.norm = nn.LayerNorm(d_hid)
        self.drop = nn.Dropout(drop)

    def forward(self, x_feat: torch.Tensor) -> torch.Tensor:
        act = (x_feat != 0).float()
        t1 = F.relu(x_feat - self.b1) * act
        t2 = F.relu(x_feat - self.b2) * act
        h = torch.cat([x_feat, t1, t2], dim=1)
        return self.drop(F.gelu(self.norm(self.proj(h))))


class GatedPhysicsBlock(nn.Module):
    """Pre-norm SiLU-gated residual block for compact physics feature fusion."""

    def __init__(self, d: int, drop: float = 0.22):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.wv = nn.Linear(d, d)
        self.wg = nn.Linear(d, d)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        return x + self.drop(F.silu(self.wg(h)) * self.wv(h))


class DMSAE(nn.Module):
    """
    Dropout-Masked Spectral Autoencoder (DMSAE) for multi-accelerometer diagnosis
    with LayerNorm-whitened latent representation (~55K core parameters).
    """

    def __init__(self, in_dim: int, recon_dim: int, d_hid: int = 128, d_emb: int = 64, n_cls: int = 4, n_heads: int = 3):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, d_hid)
        self.drop1 = nn.Dropout(0.18)
        self.fc2 = nn.Linear(d_hid, d_emb)
        self.drop2 = nn.Dropout(0.18)
        self.ln = nn.LayerNorm(d_emb)
        self.decoder = nn.Sequential(nn.Linear(d_emb, d_hid), nn.GELU(), nn.Linear(d_hid, recon_dim))
        self.main_head = nn.Linear(d_emb, n_cls)
        self.head_bank = nn.ModuleList([
            nn.Sequential(nn.Dropout(0.20), nn.Linear(d_emb, 48), nn.GELU(), nn.Linear(48, n_cls))
            for _ in range(n_heads)
        ])

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop1(F.gelu(self.fc1(x)))
        return self.ln(self.drop2(self.fc2(h)))

    def forward(self, x: torch.Tensor):
        z = self.encode(x)
        return self.main_head(z), self.decoder(z), z


class PLEGatedEncoder(nn.Module):
    """
    PLE-Gated Physics Encoder (~86K core parameters) with single-pass frozen embedding
    and 5-member diverse HeadBank for high-rate vibration + stator-current diagnosis.
    """

    def __init__(self, d_feat: int, d_ind: int, recon_dim: int, n_cls: int, d_hid: int = 72, d_emb: int = 64, n_heads: int = 5):
        super().__init__()
        self.stem = PLEThresholdStem(d_feat, d_hid)
        self.ind_proj = nn.Linear(d_ind, d_hid)
        self.blk1 = GatedPhysicsBlock(d_hid, drop=0.22)
        self.blk2 = GatedPhysicsBlock(d_hid, drop=0.22)
        self.emb_proj = nn.Sequential(nn.Linear(d_hid, d_emb), nn.LayerNorm(d_emb))
        self.recon_head = nn.Sequential(nn.Linear(d_emb, 48), nn.GELU(), nn.Linear(48, recon_dim))
        self.main_head = nn.Sequential(nn.Dropout(0.18), nn.Linear(d_emb, n_cls))
        self.head_bank = nn.ModuleList([
            nn.Sequential(nn.Dropout(0.22), nn.Linear(d_emb, 48), nn.GELU(), nn.Dropout(0.18), nn.Linear(48, n_cls))
            for _ in range(n_heads)
        ])

    def encode(self, x_feat: torch.Tensor, x_ind: torch.Tensor) -> torch.Tensor:
        h = self.stem(x_feat) + self.ind_proj(x_ind)
        return self.emb_proj(self.blk2(self.blk1(h)))

    def forward(self, x_feat: torch.Tensor, x_ind: torch.Tensor):
        z = self.encode(x_feat, x_ind)
        return self.main_head(z), self.recon_head(z), z


class ActivePoolCausalGRU(nn.Module):
    """
    Compact Active-Channel Max-Pooling Causal-GRU (~30K core parameters) with direct
    skip connection and 3-member epistemic HeadBank for run-to-failure RUL prognostics.
    """

    def __init__(self, in_dim: int = 52, recon_dim: int = 24, d_proj: int = 48, hid: int = 36, n_heads: int = 3):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, d_proj), nn.LayerNorm(d_proj), nn.GELU(), nn.Dropout(0.16))
        self.gru = nn.GRU(d_proj, hid, num_layers=1, batch_first=True)
        self.z_dim = hid + d_proj
        self.norm = nn.LayerNorm(self.z_dim)
        self.recon_head = nn.Sequential(nn.Linear(self.z_dim, 32), nn.GELU(), nn.Linear(32, recon_dim))
        self.main_head = nn.Sequential(nn.Dropout(0.16), nn.Linear(self.z_dim, 32), nn.GELU(), nn.Linear(32, 1))
        self.head_bank = nn.ModuleList([
            nn.Sequential(nn.Dropout(0.20), nn.Linear(self.z_dim, 32), nn.GELU(), nn.Dropout(0.14), nn.Linear(32, 1))
            for _ in range(n_heads)
        ])

    def encode_seq(self, x: torch.Tensor) -> torch.Tensor:
        hp = self.proj(x)
        hg, _ = self.gru(hp)
        return self.norm(torch.cat([hg, hp], dim=-1))

    def forward(self, x: torch.Tensor):
        z = self.encode_seq(x)
        yl = torch.sigmoid(self.main_head(z[:, -1]).squeeze(-1))
        yp = torch.sigmoid(self.main_head(z[:, -2]).squeeze(-1))
        return yl, yp, self.recon_head(z[:, -1]), z[:, -1]


class MetaGRPOPolicy(nn.Module):
    """
    Topology-agnostic 9-dimensional policy network enabling zero-shot cross-rig
    and cross-equipment transfer across heterogeneous sensor counts and sampling rates.
    """

    def __init__(self, state_dim: int = 9, n_actions: int = 6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Linear(48, 32),
            nn.GELU(),
            nn.Linear(32, n_actions),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)
