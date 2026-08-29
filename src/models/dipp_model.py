"""A small DIPP-like wrapper connecting scene encoding, anchors and Flow."""

from __future__ import annotations

import torch
from torch import nn

from src.config import DataConfig, ModelConfig
from src.models.anchor_net import ControlAnchorNet
from src.models.encoders import SceneEncoder
from src.models.vector_field import ConditionalControlVectorField


class DIPPModel(nn.Module):
    """Educational end-to-end planning model with Flow Matching modules."""

    def __init__(
        self,
        *,
        flow_anchors: int | None = None,
        data_config: DataConfig | None = None,
        model_config: ModelConfig | None = None,
    ) -> None:
        super().__init__()
        self.data_config = data_config or DataConfig()
        self.model_config = model_config or ModelConfig()
        anchor_count = flow_anchors or self.model_config.flow_anchors

        self.scene_encoder = SceneEncoder(
            state_dim=self.data_config.state_dim,
            map_dim=self.data_config.map_feature_dim,
            hidden_dim=self.model_config.hidden_dim,
            interaction_heads=self.model_config.interaction_heads,
            future_steps=self.data_config.future_steps,
            dt=self.data_config.dt,
            reference_length=self.data_config.reference_length,
        )
        self.control_anchor_net = ControlAnchorNet(
            hidden_dim=self.model_config.hidden_dim,
            anchor_count=anchor_count,
            future_steps=self.data_config.future_steps,
            max_acceleration=self.model_config.max_acceleration,
            max_steering=self.model_config.max_steering,
        )
        self.flow_vector_field = ConditionalControlVectorField(
            hidden_dim=self.model_config.hidden_dim,
            future_steps=self.data_config.future_steps,
            heads=self.model_config.transformer_heads,
            layers=self.model_config.transformer_layers,
            dropout=self.model_config.dropout,
        )

    @property
    def anchor_count(self) -> int:
        return self.control_anchor_net.anchor_count

    def flow_matching_condition(
        self,
        ego: torch.Tensor,
        neighbors: torch.Tensor,
        map_lanes: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode the scene and generate initial control anchors."""

        agent_map, agent_agent, _ = self.scene_encoder(ego, neighbors, map_lanes)
        anchors, anchor_logits = self.control_anchor_net(agent_map, agent_agent)
        return agent_map, agent_agent, anchors, anchor_logits

    def encode_with_tokens(
        self,
        ego: torch.Tensor,
        neighbors: torch.Tensor,
        map_lanes: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Debug helper that also exposes Ego/Agent/Map tokens."""

        return self.scene_encoder(
            ego,
            neighbors,
            map_lanes,
            return_attention=True,
        )

    def integrate_flow_controls(
        self,
        controls: torch.Tensor,
        agent_map: torch.Tensor,
        agent_agent: torch.Tensor,
        *,
        steps: int,
        start_time: float = 0.0,
        end_time: float = 1.0,
        return_history: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Euler-integrate the learned conditional vector field."""

        if steps <= 0:
            raise ValueError("steps must be positive")
        if not 0.0 <= start_time < end_time <= 1.0:
            raise ValueError("require 0 <= start_time < end_time <= 1")
        state = controls
        history = [state.detach().clone()] if return_history else []
        delta_t = (end_time - start_time) / steps
        batch_size, anchor_count = state.shape[:2]

        for step in range(steps):
            time_value = start_time + step * delta_t
            flow_time = torch.full(
                (batch_size, anchor_count),
                time_value,
                device=state.device,
                dtype=state.dtype,
            )
            velocity = self.flow_vector_field(
                state, flow_time, agent_map, agent_agent
            )
            state = state + velocity * delta_t
            state = torch.stack(
                (
                    state[..., 0].clamp(
                        -self.model_config.max_acceleration,
                        self.model_config.max_acceleration,
                    ),
                    state[..., 1].clamp(
                        -self.model_config.max_steering,
                        self.model_config.max_steering,
                    ),
                ),
                dim=-1,
            )
            if return_history:
                history.append(state.detach().clone())

        if return_history:
            return state, history
        return state

    @torch.no_grad()
    def sample_flow_controls(
        self,
        ego: torch.Tensor,
        neighbors: torch.Tensor,
        map_lanes: torch.Tensor,
        *,
        flow_steps: int,
        return_history: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Generate anchors and integrate all of them from t=0 to t=1."""

        agent_map, agent_agent, anchors, _ = self.flow_matching_condition(
            ego, neighbors, map_lanes
        )
        return self.integrate_flow_controls(
            anchors,
            agent_map,
            agent_agent,
            steps=flow_steps,
            return_history=return_history,
        )

    @torch.no_grad()
    def plan_with_flow_matching(
        self,
        ego: torch.Tensor,
        neighbors: torch.Tensor,
        map_lanes: torch.Tensor,
        ref_line: torch.Tensor,
        planner: object,
    ):
        """Delegate final selection to a planner implementing ``plan``."""

        if not hasattr(planner, "plan"):
            raise TypeError("planner must provide a plan(model, ...) method")
        return planner.plan(self, ego, neighbors, map_lanes, ref_line)
