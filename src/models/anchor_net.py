"""Best-of-A initial control proposal network."""

from __future__ import annotations

import math

import torch
from torch import nn


CONTROL_BEHAVIOR_NAMES: tuple[str, ...] = ("proceed", "yield", "creep", "stop")


class ControlAnchorNet(nn.Module):
    """Generate A scenario-conditioned control-sequence proposals.

    A learnable prototype gives each anchor a different initial *interaction
    strategy* (proceed/yield/creep/stop).  Route geometry remains conditioned
    through map features and the neural residual rather than being confused
    with the longitudinal right-of-way decision.
    """

    def __init__(
        self,
        *,
        hidden_dim: int,
        anchor_count: int,
        future_steps: int,
        max_acceleration: float,
        max_steering: float,
    ) -> None:
        super().__init__()
        if anchor_count <= 0:
            raise ValueError("anchor_count must be positive")
        self.anchor_count = anchor_count
        self.future_steps = future_steps
        self.anchor_embedding = nn.Parameter(
            torch.randn(anchor_count, hidden_dim) * 0.02
        )
        prototype = self._initial_prototypes(anchor_count, future_steps)
        self.control_prototypes = nn.Parameter(prototype)

        input_dim = hidden_dim * 3  # agent_map + agent_agent + anchor embedding
        self.residual_decoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, future_steps * 2),
        )
        self.score_head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.register_buffer(
            "control_scale",
            torch.tensor([max_acceleration, max_steering], dtype=torch.float32),
        )

    @staticmethod
    def _initial_prototypes(anchor_count: int, future_steps: int) -> torch.Tensor:
        time = torch.linspace(0.0, 1.0, future_steps)
        prototypes = torch.zeros(anchor_count, future_steps, 2)
        for anchor_index in range(anchor_count):
            role = anchor_index % 4
            if role == 0:  # proceed: preserve or slightly increase speed
                prototypes[anchor_index, :, 0] = 0.12
            elif role == 1:  # yield: smoothly settle to a lower speed
                prototypes[anchor_index, :, 0] = -0.70 * (1.0 - 0.20 * time)
            elif role == 2:  # creep: brake first, then move slowly
                prototypes[anchor_index, :, 0] = -1.50 * (1.0 - time).clamp_min(0.0)
            else:  # stop: decisive but bounded braking before the conflict zone
                prototypes[anchor_index, :, 0] = -2.00 * (1.0 - time).clamp_min(0.12)
        return prototypes

    @staticmethod
    def behavior_name(anchor_index: int) -> str:
        """Return the inspectable initial strategy associated with one anchor."""

        return CONTROL_BEHAVIOR_NAMES[anchor_index % len(CONTROL_BEHAVIOR_NAMES)]

    def forward(
        self, agent_map: torch.Tensor, agent_agent: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if agent_map.shape != agent_agent.shape:
            raise ValueError("agent_map and agent_agent must have identical shapes")
        batch_size, hidden_dim = agent_map.shape
        embeddings = self.anchor_embedding[None].expand(batch_size, -1, -1)
        map_features = agent_map[:, None].expand(-1, self.anchor_count, -1)
        agent_features = agent_agent[:, None].expand(-1, self.anchor_count, -1)
        combined = torch.cat((map_features, agent_features, embeddings), dim=-1)

        residual = self.residual_decoder(combined).view(
            batch_size, self.anchor_count, self.future_steps, 2
        )
        # Residual is bounded.  The learnable prototype remains easy to inspect.
        residual = 0.35 * torch.tanh(residual) * self.control_scale
        controls = self.control_prototypes[None] + residual
        controls = torch.stack(
            (
                controls[..., 0].clamp(-self.control_scale[0], self.control_scale[0]),
                controls[..., 1].clamp(-self.control_scale[1], self.control_scale[1]),
            ),
            dim=-1,
        )
        logits = self.score_head(combined).squeeze(-1)
        return controls, logits
