from __future__ import annotations

import torch
import torch.nn as nn


class TinyMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(1024, 64)
        self.norm = nn.LayerNorm(64)
        self.fc1 = nn.Linear(64, 128)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(128, 64)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(token_ids)
        x = self.norm(x)
        x = self.fc1(x)
        x = self.act(x)
        return self.fc2(x)


def build_model() -> nn.Module:
    return TinyMLP()


def sample_inputs() -> tuple[torch.Tensor]:
    token_ids = torch.randint(0, 1024, (2, 16), dtype=torch.long)
    return (token_ids,)


def token_count(sample_inputs: tuple[torch.Tensor]) -> int:
    return int(sample_inputs[0].numel())
