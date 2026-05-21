from __future__ import annotations

import torch
import torch.nn as nn


class TinyTransformerBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(4096, 64)
        self.norm1 = nn.LayerNorm(64)
        self.attn = nn.MultiheadAttention(
            embed_dim=64,
            num_heads=4,
            dropout=0.0,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(64)
        self.ffn_in = nn.Linear(64, 256)
        self.act = nn.GELU()
        self.ffn_out = nn.Linear(256, 64)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(token_ids)
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        h = self.norm2(x)
        h = self.ffn_out(self.act(self.ffn_in(h)))
        return x + h


def build_model() -> nn.Module:
    return TinyTransformerBlock()


def sample_inputs() -> tuple[torch.Tensor]:
    token_ids = torch.randint(0, 4096, (2, 32), dtype=torch.long)
    return (token_ids,)


def token_count(sample_inputs: tuple[torch.Tensor]) -> int:
    return int(sample_inputs[0].numel())
