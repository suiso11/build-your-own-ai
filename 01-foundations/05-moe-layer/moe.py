"""Mixture-of-Experts layer in PyTorch: top-k softmax gating over feed-forward
experts plus a Switch-style load-balancing auxiliary loss."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Expert(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class MoELayer(nn.Module):
    def __init__(self, d_model, d_ff, n_experts=4, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.n_experts = n_experts
        self.gate = nn.Linear(d_model, n_experts)
        self.experts = nn.ModuleList([Expert(d_model, d_ff) for _ in range(n_experts)])
        self.last_routing = None
        self.aux_loss = None

    def forward(self, x, top_k=1):
        """x: [..., d_model] -> same shape. Sets last_routing and aux_loss."""
        if not 1 <= top_k <= self.n_experts:
            raise ValueError("top_k must be between 1 and n_experts")
        flat = x.reshape(-1, x.shape[-1])
        probs = F.softmax(self.gate(flat), dim=-1)
        topk_w, topk_idx = torch.topk(probs, top_k, dim=-1)
        topk_w = topk_w / topk_w.sum(-1, keepdim=True)
        out = torch.zeros_like(flat)
        for e, expert in enumerate(self.experts):
            mask = topk_idx == e
            rows = mask.any(dim=-1).nonzero(as_tuple=True)[0]
            if rows.numel() == 0:
                continue
            w = (topk_w * mask).sum(dim=-1, keepdim=True)[rows]
            out = out.index_add(0, rows, expert(flat[rows]) * w)
        counts = torch.stack([(topk_idx == e).float().sum() for e in range(self.n_experts)])
        frac = counts / (flat.shape[0] * top_k)
        density = probs.mean(dim=0)
        self.aux_loss = self.n_experts * (frac * density).sum()
        self.last_routing = topk_idx.detach()
        return out.reshape_as(x)
