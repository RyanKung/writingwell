"""Shared tiny multi-task Transformer encoder + 4 task heads in PyTorch.

Exact Pre-Norm Transformer architecture mirrored in pure Rust
(`crates/writingwell-core/src/ml.rs`) for bit-consistent inference.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    """Tanh-approximated GELU matching the pure-Rust implementation."""
    return F.gelu(x, approximate="tanh")


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.ln1 = nn.LayerNorm(d_model, eps=1e-5)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model, eps=1e-5)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, L, D], mask: [B, L] (1 for real tokens, 0 for PAD)
        bsz, seq_len, d_model = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, L, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale  # [B, H, L, L]
        key_mask = (mask[:, None, None, :] == 0)
        scores = scores.masked_fill(key_mask, -1e9)
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        x = x + self.proj(out)

        h2 = self.ln2(x)
        x = x + self.fc2(gelu_tanh(self.fc1(h2)))
        return x


class WritingWellMT(nn.Module):
    """One shared tiny encoder + 4 task heads (GEC, Confusable, Synonym, NLI)."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 256,
        max_len: int = 64,
        num_gec_tags: int = 7,
        num_confusable: int = 12,
        syn_dim: int = 64,
        num_nli: int = 3,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.max_len = max_len
        self.num_gec_tags = num_gec_tags
        self.num_confusable = num_confusable
        self.syn_dim = syn_dim
        self.num_nli = num_nli

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.emb_ln = nn.LayerNorm(d_model, eps=1e-5)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)]
        )
        self.final_ln = nn.LayerNorm(d_model, eps=1e-5)

        # 4 lightweight task heads
        self.gec_head = nn.Linear(d_model, num_gec_tags)
        self.confusable_head = nn.Linear(d_model, num_confusable)
        self.syn_proj = nn.Linear(d_model, syn_dim)
        self.nli_head = nn.Linear(d_model, num_nli)

    def encode(self, input_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        seq_len = input_ids.size(1)
        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        x = self.emb_ln(self.tok_emb(input_ids) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x, mask)
        return self.final_ln(x)

    def forward_gec(self, input_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.gec_head(self.encode(input_ids, mask))

    def forward_confusable(self, input_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.confusable_head(self.encode(input_ids, mask))

    def forward_syn_vec(self, input_ids: torch.Tensor, mask: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        hidden = self.encode(input_ids, mask)
        idx = positions.view(-1, 1, 1).expand(-1, 1, hidden.size(-1))
        gathered = hidden.gather(1, idx).squeeze(1)
        return F.normalize(self.syn_proj(gathered), p=2, dim=-1)

    def forward_nli(self, input_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        hidden = self.encode(input_ids, mask)
        return self.nli_head(hidden[:, 0, :])
