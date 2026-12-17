"""Word2vec-style skip-gram embedding model with negative sampling (PyTorch).

Trains input/output embedding tables on (center, context) pairs from a token
stream, then exposes similarity and nearest-neighbor lookup.
"""

import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F


class SkipGram(nn.Module):
    def __init__(self, vocab_size, dim=16, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.in_emb = nn.Embedding(vocab_size, dim)
        self.out_emb = nn.Embedding(vocab_size, dim)
        bound = 0.5 / dim
        nn.init.uniform_(self.in_emb.weight, -bound, bound)
        nn.init.zeros_(self.out_emb.weight)

    def vectors(self):
        return self.in_emb.weight.detach()


def train_skipgram(token_ids, vocab_size, dim=16, window=1, negatives=2,
                   epochs=30, lr=0.1, seed=0):
    """Train on a single token stream; returns (model, loss_history)."""
    model = SkipGram(vocab_size, dim, seed)
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed)
    pairs = [
        (token_ids[i], token_ids[j])
        for i in range(len(token_ids))
        for j in range(max(0, i - window), min(len(token_ids), i + window + 1))
        if i != j
    ]
    if not pairs:
        raise ValueError("not enough tokens to form context pairs")
    # Shuffle once with the seeded rng so pair order is deterministic.
    rng.shuffle(pairs)
    centers = torch.tensor([p[0] for p in pairs], dtype=torch.long)
    positives = torch.tensor([p[1] for p in pairs], dtype=torch.long)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for _ in range(epochs):
        negs = torch.randint(0, vocab_size, (len(pairs), negatives), generator=gen)
        v = model.in_emb(centers)
        u_pos = model.out_emb(positives)
        u_neg = model.out_emb(negs)
        pos_score = (v * u_pos).sum(-1)
        neg_score = (v.unsqueeze(1) * u_neg).sum(-1)
        loss = -(F.logsigmoid(pos_score) + F.logsigmoid(-neg_score).sum(-1)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    model.eval()
    return model, losses


def cosine_similarity(model, a, b):
    va = model.in_emb.weight[a].detach()
    vb = model.in_emb.weight[b].detach()
    return float(torch.dot(va, vb) / (va.norm() * vb.norm() + 1e-12))


def nearest_neighbors(model, token_id, k=3, exclude_self=True):
    """Return [(token_id, cosine_similarity), ...] sorted by descending similarity."""
    w = model.in_emb.weight.detach()
    target = w[token_id]
    sims = (w @ target) / (w.norm(dim=1) * target.norm() + 1e-12)
    order = torch.argsort(sims, descending=True).tolist()
    out = []
    for idx in order:
        if exclude_self and idx == token_id:
            continue
        out.append((idx, float(sims[idx])))
        if len(out) == k:
            break
    return out


def save(model, path):
    torch.save({"in_emb": model.in_emb.weight.detach(),
                "out_emb": model.out_emb.weight.detach()}, path)


def load(path, vocab_size, dim=16, seed=0):
    state = torch.load(path, weights_only=True)
    model = SkipGram(vocab_size, dim, seed)
    model.in_emb.weight.data.copy_(state["in_emb"])
    model.out_emb.weight.data.copy_(state["out_emb"])
    model.eval()
    return model
