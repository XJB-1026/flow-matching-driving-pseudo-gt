"""Conditional rectified-flow vector field for control sequences."""

from __future__ import annotations

import math

import torch
from torch import nn


class SinusoidalTimeEmbedding(nn.Module):
    """Embed scalar Flow time t in [0, 1] into a feature vector."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        if hidden_dim < 4:
            raise ValueError("hidden_dim must be at least 4")
        self.hidden_dim = hidden_dim
        half = hidden_dim // 2
        frequencies = torch.exp(
            -math.log(10_000.0) * torch.arange(half, dtype=torch.float32) / max(1, half - 1)
        )
        self.register_buffer("frequencies", frequencies)
        self.mlp = nn.Sequential(
            nn.Linear(half * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        angles = time[..., None] * self.frequencies * (2.0 * math.pi)
        embedding = torch.cat((angles.sin(), angles.cos()), dim=-1)
        return self.mlp(embedding)


class ConditionalControlVectorField(nn.Module):
    """Predict d(control_sequence)/dt conditioned on the driving scene."""

    def __init__(
        self,
        *,
        hidden_dim: int,
        future_steps: int,
        heads: int,
        layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.future_steps = future_steps
        self.control_embedding = nn.Linear(2, hidden_dim)
        self.time_embedding = SinusoidalTimeEmbedding(hidden_dim)
        self.context_projection = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.position_embedding = nn.Parameter(
            torch.randn(1, future_steps, hidden_dim) * 0.01
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.temporal_encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.output_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(
        self,
        x_t: torch.Tensor,
        flow_time: torch.Tensor,
        agent_map: torch.Tensor,
        agent_agent: torch.Tensor,
    ) -> torch.Tensor:
        if x_t.ndim != 4 or x_t.shape[-1] != 2:
            raise ValueError(f"x_t must be [B,A,T,2], got {tuple(x_t.shape)}")
        batch_size, anchor_count, steps, _ = x_t.shape
        if steps != self.future_steps:
            raise ValueError(
                f"expected {self.future_steps} future steps, got {steps}"
            )
        if flow_time.shape != (batch_size, anchor_count):
            raise ValueError(
                f"flow_time must be [B,A], got {tuple(flow_time.shape)}"
            )

        flat_count = batch_size * anchor_count
        controls = x_t.reshape(flat_count, steps, 2)
        tokens = self.control_embedding(controls)

        t_embedding = self.time_embedding(flow_time.reshape(flat_count))[:, None, :]
        context = torch.cat((agent_map, agent_agent), dim=-1)
        context = self.context_projection(context)
        context = (
            context[:, None, :]
            .expand(-1, anchor_count, -1)
            .reshape(flat_count, 1, -1)
        )
        tokens = tokens + self.position_embedding[:, :steps] + t_embedding + context
        tokens = self.temporal_encoder(tokens)
        velocity = self.output_head(tokens)
        return velocity.reshape(batch_size, anchor_count, steps, 2)
