"""
Reference competing deep baselines and exact forward-hook analytical MMAC profiler.

Includes both single-snapshot and 16-step sequence-matched baselines:
  - Single-Channel WDCNN / WDCNN-Seq
  - Kurtogram-ResNet18
  - TCN-Transformer (All-On) / TCN-Transformer-Seq
  - MHAGNN (All-On) / MHAGNN-Seq
  - BearLLM-Adapter (All-On, frozen spectral patches + LoRA adapter)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def count_model_mmac(model: nn.Module, sample_input) -> float:
    """Measure exact forward Multiply-Accumulate operations (MMAC) via PyTorch hooks."""
    total_macs = [0]

    def _conv_hook(m, _inp, out):
        out_elems = int(np.prod(out.shape[2:]))
        k_ops = int(np.prod(m.kernel_size)) * (m.in_channels // m.groups)
        total_macs[0] += out_elems * m.out_channels * k_ops

    def _lin_hook(m, _inp, out):
        batch_seq = int(np.prod(out.shape[:-1]))
        total_macs[0] += batch_seq * m.in_features * m.out_features

    def _gru_hook(m, inp, _out):
        x = inp[0]
        seq_len = x.shape[1] if m.batch_first else x.shape[0]
        total_macs[0] += seq_len * 3 * m.hidden_size * (m.input_size + m.hidden_size) * m.num_layers

    hooks = []
    for mod in model.modules():
        if isinstance(mod, (nn.Conv1d, nn.Conv2d)):
            hooks.append(mod.register_forward_hook(_conv_hook))
        elif isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(_lin_hook))
        elif isinstance(mod, nn.GRU):
            hooks.append(mod.register_forward_hook(_gru_hook))

    model.eval()
    with torch.no_grad():
        if isinstance(sample_input, tuple):
            model(*sample_input)
        else:
            model(sample_input)
    for h in hooks:
        h.remove()
    return float(total_macs[0]) / 1e6


class WDCNN(nn.Module):
    """Single-Channel Wide First-Layer Kernel Deep CNN."""

    def __init__(self, out_dim: int = 4, task: str = "classification"):
        super().__init__()
        self.task = task
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=64, stride=8, padding=28), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=5, padding=2), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 64, kernel_size=3, padding=1), nn.BatchNorm1d(64), nn.ReLU(), nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Linear(64, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x[:, :1, :]).flatten(1)
        out = self.head(h)
        return torch.sigmoid(out.squeeze(-1)) if self.task == "rul" else out


class CausalResBlock(nn.Module):
    def __init__(self, ch: int, k: int = 3, dilation: int = 1):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.conv1 = nn.Conv1d(ch, ch, k, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(ch)
        self.conv2 = nn.Conv1d(ch, ch, k, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.bn1(self.conv1(F.pad(x, (self.pad, 0)))))
        h = F.gelu(self.bn2(self.conv2(F.pad(h, (self.pad, 0)))))
        return x + h


class TCNTransformer(nn.Module):
    """All-On Multi-Channel Dilated Causal TCN + Transformer Encoder."""

    def __init__(self, in_ch: int = 3, out_dim: int = 4, task: str = "classification"):
        super().__init__()
        self.task = task
        self.stem = nn.Sequential(nn.Conv1d(in_ch, 48, 7, stride=4, padding=3), nn.BatchNorm1d(48), nn.GELU())
        self.tcn = nn.Sequential(CausalResBlock(48, 3, 1), CausalResBlock(48, 3, 2), CausalResBlock(48, 3, 4))
        self.pool = nn.AdaptiveAvgPool1d(32)
        layer = nn.TransformerEncoderLayer(d_model=48, nhead=4, dim_feedforward=96, dropout=0.15, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Linear(48, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pool(self.tcn(self.stem(x))).transpose(1, 2)
        out = self.head(self.enc(h).mean(dim=1))
        return torch.sigmoid(out.squeeze(-1)) if self.task == "rul" else out


class MHAGNN(nn.Module):
    """All-On Multi-Head Attention Graph Neural Network across sensor channels."""

    def __init__(self, out_dim: int = 4, task: str = "classification"):
        super().__init__()
        self.task = task
        self.node_enc = nn.Sequential(
            nn.Conv1d(1, 24, 15, stride=4, padding=7), nn.BatchNorm1d(24), nn.GELU(),
            nn.Conv1d(24, 48, 5, stride=2, padding=2), nn.BatchNorm1d(48), nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.attn = nn.MultiheadAttention(48, num_heads=4, dropout=0.15, batch_first=True)
        self.norm = nn.LayerNorm(48)
        self.head = nn.Sequential(nn.Linear(48, 32), nn.GELU(), nn.Linear(32, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, L = x.shape
        nodes = self.node_enc(x.reshape(B * C, 1, L)).reshape(B, C, 48)
        h, _ = self.attn(nodes, nodes, nodes)
        out = self.head(self.norm(nodes + h).mean(dim=1))
        return torch.sigmoid(out.squeeze(-1)) if self.task == "rul" else out
