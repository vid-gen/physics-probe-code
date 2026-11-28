"""Frozen-feature binary readout heads, returning one logit per video.

R3 follows the official V-JEPA2 learned-query cross-attention + FFN pattern.
Differences: input features are projected to a fixed 256-dimensional attention
space, learned time positions are shared by the 16 spatial cells, the block uses
pre-norm query/token attention with residuals, and 1/4 queries are flattened into
a binary classifier. It is not a copy of the official full-width pooler.
"""
from __future__ import annotations

import torch
from torch import nn


class MomentMLP(nn.Module):
    """[temporal mean,max,population std] -> LayerNorm -> 256-unit MLP."""

    def __init__(self, input_dim: int):
        super().__init__()
        if not isinstance(input_dim, int) or input_dim < 1:
            raise ValueError("input_dim must be a positive integer")
        self.input_dim = input_dim
        self.net = nn.Sequential(nn.LayerNorm(3 * input_dim),
                                 nn.Linear(3 * input_dim, 256), nn.GELU(),
                                 nn.Dropout(0.2), nn.Linear(256, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3 and x.shape[1] > 0 and x.shape[2] == self.input_dim:
            x = torch.cat((x.mean(1), x.amax(1), x.std(1, unbiased=False)), dim=-1)
        elif x.ndim != 2 or x.shape[1] != 3 * self.input_dim:
            raise ValueError("MomentMLP expects [B,T,D] or precomputed [B,3D]")
        return self.net(x).squeeze(-1)


class QueryAttention(nn.Module):
    """One cross-attention/FFN block over [B,T,16,D], using 1 or 4 queries."""

    def __init__(self, input_dim: int, time_steps: int, num_queries: int = 1):
        super().__init__()
        if not isinstance(input_dim, int) or input_dim < 1:
            raise ValueError("input_dim must be a positive integer")
        if not isinstance(time_steps, int) or time_steps < 1:
            raise ValueError("time_steps must be a positive integer")
        if num_queries not in (1, 4):
            raise ValueError("num_queries must be 1 or 4")
        self.input_dim, self.time_steps = input_dim, time_steps
        self.num_queries, self.attention_dim = num_queries, 256
        self.input_projection = nn.Linear(input_dim, self.attention_dim)
        self.temporal_position = nn.Parameter(torch.empty(1, time_steps, 1, self.attention_dim))
        self.query_tokens = nn.Parameter(torch.empty(1, num_queries, self.attention_dim))
        nn.init.trunc_normal_(self.temporal_position, std=0.02)
        nn.init.trunc_normal_(self.query_tokens, std=0.02)
        self.query_norm = nn.LayerNorm(self.attention_dim)
        self.token_norm = nn.LayerNorm(self.attention_dim)
        self.attention = nn.MultiheadAttention(self.attention_dim, 8, batch_first=True)
        self.ffn_norm = nn.LayerNorm(self.attention_dim)
        self.ffn = nn.Sequential(nn.Linear(self.attention_dim, 4 * self.attention_dim),
                                 nn.GELU(), nn.Linear(4 * self.attention_dim, self.attention_dim))
        self.output_norm = nn.LayerNorm(self.attention_dim)
        self.classifier = nn.Linear(num_queries * self.attention_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or tuple(x.shape[1:]) != (self.time_steps, 16, self.input_dim):
            raise ValueError("QueryAttention expects [B,time_steps,16,input_dim]")
        tokens = (self.input_projection(x) + self.temporal_position).flatten(1, 2)
        queries = self.query_tokens.expand(x.shape[0], -1, -1)
        tokens = self.token_norm(tokens)
        attended, _ = self.attention(self.query_norm(queries), tokens, tokens, need_weights=False)
        queries = queries + attended
        queries = queries + self.ffn(self.ffn_norm(queries))
        return self.classifier(self.output_norm(queries).flatten(1)).squeeze(-1)
