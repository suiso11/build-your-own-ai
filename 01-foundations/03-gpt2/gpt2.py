"""Minimal GPT-2: the PyTorch Transformer from 02-transformer plus a training
loop, sampling generation, and save/load. Pairs with the BPE tokenizer in
01-bpe-tokenizer.
"""

import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parents[1] / "02-transformer"))
sys.path.insert(0, str(_HERE.parents[1] / "01-bpe-tokenizer"))

from bpe import BPETokenizer  # noqa: E402
from transformer import Transformer  # noqa: E402


def train(model, token_stream, steps=50, seq_len=16, batch_size=8, lr=3e-3, seed=0):
    """Train next-token prediction on a flat token list; returns per-step losses."""
    ids = torch.tensor(list(token_stream), dtype=torch.long)
    if len(ids) <= seq_len + 1:
        raise ValueError("token_stream must be longer than seq_len + 1")
    rng = random.Random(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    losses = []
    for _ in range(steps):
        starts = [rng.randrange(0, len(ids) - seq_len - 1) for _ in range(batch_size)]
        x = torch.stack([ids[s:s + seq_len] for s in starts])
        y = torch.stack([ids[s + 1:s + seq_len + 1] for s in starts])
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    model.eval()
    return losses


def generate(model, prompt_ids, max_new_tokens, temperature=0.8, top_k=None, seed=0):
    """Autoregressive sampling; greedy when temperature <= 0."""
    torch.manual_seed(seed)
    ids = list(prompt_ids)
    if not ids:
        ids = [0]
    model.eval()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            window = ids[-model.max_len:]
            logits = model(torch.tensor(window, dtype=torch.long))[-1]
            if temperature <= 0:
                nxt = int(torch.argmax(logits))
            else:
                logits = logits / temperature
                if top_k is not None:
                    k = min(top_k, logits.numel())
                    vals, _ = torch.topk(logits, k)
                    logits = logits.masked_fill(logits < vals[-1], float("-inf"))
                nxt = int(torch.multinomial(F.softmax(logits, dim=-1), 1))
            ids.append(nxt)
    return ids


def save(model, path):
    torch.save(model.state_dict(), path)


def load(path, **model_kwargs):
    model = Transformer(**model_kwargs)
    model.load_state_dict(torch.load(path, weights_only=True))
    model.eval()
    return model


def tokenize_text(tokenizer, text):
    return tokenizer.encode(text)


def detokenize_text(tokenizer, ids):
    return tokenizer.decode(ids)
