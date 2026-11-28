"""Bag and temporal heads for frozen IntPhys features.

Scores are logits for label 1 (impossible). R1 is a frame bag; R2 uses each
frame and its preceding difference; R3 adds learned temporal positions.
R0 concatenates temporal means of spatial cells. R1 uses all cells as a bag;
R2 uses each (time, cell) as an instance, with differences along cell-local time.
R3 uses T x 16 cells, sharing each temporal position across its spatial cells.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn


@dataclass(frozen=True)
class HeadConfig:
    name: str = "R2"
    hidden_dim: int = 256
    dropout: float = 0.4
    pooling: str = "lse"
    lse_r: float = 3.0
    topk_fraction: float = 0.2
    l2_C: float = 1.0
    num_queries: int = 1
    attention_dim: int = 256
    ranking_lambda: float = 0.5
    ranking_margin: float = 1.0

    def __post_init__(self):
        if self.name.upper() not in {"R0", "R1", "R2", "R2B", "R3", "R4"}:
            raise ValueError(f"unknown head {self.name!r}")
        if self.hidden_dim < 1 or self.attention_dim < 1:
            raise ValueError("hidden and attention dimensions must be positive")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0,1)")
        if self.pooling not in {"lse", "topk"} or self.lse_r <= 0:
            raise ValueError("pooling must be lse/topk, and lse_r positive")
        if not 0 < self.topk_fraction <= 1 or self.l2_C <= 0:
            raise ValueError("topk_fraction must be in (0,1], and C positive")
        if self.ranking_lambda < 0 or self.ranking_margin < 0:
            raise ValueError("ranking weights and margins must be nonnegative")
        if self.name.upper() == "R3" and self.num_queries != 1:
            raise ValueError("R3 uses exactly one query")
        if not 1 <= self.num_queries <= 4:
            raise ValueError("query count must be 1 to 4")


def instances(x: torch.Tensor) -> torch.Tensor:
    if x.ndim not in (3, 4) or min(x.shape) < 1:
        raise ValueError("expected nonempty [batch,time,dim] or [batch,time,cells,dim]")
    return x.reshape(x.shape[0], -1, x.shape[-1])


def mlp(input_dim: int, config: HeadConfig) -> nn.Sequential:
    return nn.Sequential(nn.Linear(input_dim, config.hidden_dim), nn.GELU(),
                         nn.Dropout(config.dropout),
                         nn.Linear(config.hidden_dim, 1))


def time_features(x: torch.Tensor) -> torch.Tensor:
    """Return temporal/global or temporal-cell instances without channel concatenation."""
    return instances(x)


def temporal_features(x: torch.Tensor) -> torch.Tensor:
    """Return [h, delta] instances, differencing time within the same cell.

    Input controls and fold standardization precede this operation. Flatten
    (time, cell) only after differencing, so no delta ever crosses cell borders.
    """
    instances(x)
    delta = torch.cat((torch.zeros_like(x[:, :1]), x[:, 1:] - x[:, :-1]), dim=1)
    return instances(torch.cat((x, delta), dim=-1))


class MomentMLP(nn.Module):
    def __init__(self, input_dim: int, config: HeadConfig):
        super().__init__()
        self.net = mlp(3 * input_dim, config)

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        z = instances(x)
        summary = torch.cat((z.mean(1), z.amax(1), z.std(1, unbiased=False)), dim=-1)
        score = self.net(summary).squeeze(-1)
        return (score, None) if return_attention else score


class WindowMIL(nn.Module):
    def __init__(self, input_dim: int, config: HeadConfig):
        super().__init__()
        self.net = mlp(2 * input_dim, config)
        self.config = config

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        local = self.net(temporal_features(x)).squeeze(-1)
        if self.config.pooling == "lse":
            r = self.config.lse_r
            score = (torch.logsumexp(r * local, dim=1) - math.log(local.shape[1])) / r
        else:
            k = max(1, math.ceil(self.config.topk_fraction * local.shape[1]))
            score = local.topk(k, dim=1).values.mean(1)
        return (score, None) if return_attention else score


class QueryAttention(nn.Module):
    """Learned-query attention with one learned position per temporal slice."""
    def __init__(self, input_dim: int, config: HeadConfig, time_steps: int | None = None):
        super().__init__()
        if config.name.upper() == "R3" and (not isinstance(time_steps, int) or time_steps < 1):
            raise ValueError("R3 requires a positive integer time_steps")
        a = config.attention_dim
        if config.name.upper() == "R3":
            self.temporal_position = nn.Parameter(torch.empty(time_steps, input_dim))
            nn.init.normal_(self.temporal_position, std=1.0)
        self.query = nn.Parameter(torch.empty(config.num_queries, a))
        nn.init.normal_(self.query, std=0.02)
        self.key = nn.Linear(input_dim, a)
        self.value = nn.Linear(input_dim, a)
        self.net = mlp(a * config.num_queries, config)
        self.scale = math.sqrt(a)

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        instances(x)
        if hasattr(self, "temporal_position"):
            if x.shape[1] != self.temporal_position.shape[0]:
                raise ValueError("R3 input time length differs from fitted temporal positions")
            position = self.temporal_position[None]
            if x.ndim == 4:
                position = position.unsqueeze(2)
            x = x + position
        z = instances(x)
        weight = torch.softmax(torch.einsum("qa,bka->bqk", self.query, self.key(z)) / self.scale, dim=-1)
        pooled = torch.einsum("bqk,bka->bqa", weight, self.value(z))
        score = self.net(pooled.flatten(1)).squeeze(-1)
        if return_attention:
            layout = weight.reshape(x.shape[0], self.query.shape[0], *x.shape[1:-1])
            return score, layout[:, 0] if self.query.shape[0] == 1 else layout
        return score


def make_head(input_dim: int, config: HeadConfig, *, time_steps: int | None = None) -> nn.Module:
    name = config.name.upper()
    if name == "R1":
        return MomentMLP(input_dim, config)
    if name in {"R2", "R2B"}:
        return WindowMIL(input_dim, config)
    if name == "R3":
        return QueryAttention(input_dim, config, time_steps)
    if name == "R4":
        raise ValueError("R4 is a second-pass interface; use TokenAttentionProbe explicitly")
    raise ValueError("R0 uses the fp64 logistic solver, not an AdamW head")
