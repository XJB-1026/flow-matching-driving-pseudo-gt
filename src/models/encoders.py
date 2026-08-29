"""Scene encoders used by the educational DIPP-like model.

The architecture intentionally separates Ego, Agent, and Map streams before
fusion.  That mirrors the modelling idea in the user's resume while remaining
small enough to inspect tensor-by-tensor.
"""

from __future__ import annotations

import torch
from torch import nn

from src.models.interaction import INTERACTION_FEATURE_DIM, build_interaction_features


class SequenceEncoder(nn.Module):
    """Encode a temporal state sequence with a single-layer GRU."""

    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.output_norm = nn.LayerNorm(hidden_dim)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        if sequence.ndim != 3:
            raise ValueError(f"sequence must be [B,T,F], got {tuple(sequence.shape)}")
        sequence = self.input_norm(sequence)
        _, hidden = self.gru(sequence)
        return self.output_norm(hidden[-1])


class MapEncoder(nn.Module):
    """Encode map points while retaining one token per lane polyline."""

    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.point_mlp = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.output_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self, map_lanes: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if map_lanes.ndim != 4:
            raise ValueError(
                f"map_lanes must be [B,L,P,F], got {tuple(map_lanes.shape)}"
            )
        if map_lanes.shape[1] == 0:
            raise ValueError("map_lanes must contain at least one lane polyline")
        valid_lanes = map_lanes.abs().sum(dim=(2, 3)) > 1e-6
        # Feature 6 was a future-derived behaviour label in the original toy
        # data.  Never let an accidentally supplied hint leak the target action
        # into the planner.  The new dataset keeps it zero and places genuine
        # lane-role metadata at feature 9 instead.
        model_map_lanes = map_lanes.clone()
        if model_map_lanes.shape[-1] > 6:
            model_map_lanes[..., 6] = 0.0
        point_tokens = self.point_mlp(model_map_lanes)
        # Pool points within each polyline only.  Keeping the resulting
        # [B,L,D] tokens lets Cross-Attention select relevant lanes later.
        lane_tokens = self.output_norm(point_tokens.mean(dim=2))
        masked_lane_tokens = lane_tokens.masked_fill(~valid_lanes[..., None], -1e4)
        map_token = masked_lane_tokens.max(dim=1).values
        no_valid_lanes = ~valid_lanes.any(dim=1)
        map_token = torch.where(
            no_valid_lanes[:, None], torch.zeros_like(map_token), map_token
        )
        return map_token, lane_tokens, valid_lanes


class IntersectionInteractionEncoder(nn.Module):
    """Let the ego query individual agents and lane polylines.

    Risk features stay attached to each neighbour token instead of being
    pooled before fusion.  The ego token is the query; valid agent tokens and
    map lane tokens are the keys and values.
    """

    def __init__(self, hidden_dim: int = 64, heads: int = 4) -> None:
        super().__init__()
        if heads <= 0:
            raise ValueError("heads must be positive")
        if hidden_dim % heads != 0:
            raise ValueError("hidden_dim must be divisible by heads")
        self.risk_embedding = nn.Sequential(
            nn.Linear(INTERACTION_FEATURE_DIM, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=heads,
            batch_first=True,
        )
        self.output_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        ego_token: torch.Tensor,
        agent_tokens: torch.Tensor,
        map_tokens: torch.Tensor,
        interaction_feats: torch.Tensor,
        valid_agents: torch.Tensor,
        valid_map_tokens: torch.Tensor | None = None,
        *,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return an ego-conditioned scene context and optional attention maps.

        Parameters use the following shapes: ego ``[B,D]``, agents
        ``[B,N,D]``, map lanes ``[B,L,D]``, and interaction features
        ``[B,N,13]`` (kinematics plus conflict timing),
        and valid-agent mask ``[B,N]``.  ``valid_map_tokens`` is optional for
        dense maps but should be supplied for padded map inputs.  When
        requested, attention weights are ``[B,heads,1,N+L]``.
        """

        if ego_token.ndim != 2:
            raise ValueError("ego_token must be [B,D]")
        if agent_tokens.ndim != 3:
            raise ValueError("agent_tokens must be [B,N,D]")
        if map_tokens.ndim != 3 or map_tokens.shape[1] == 0:
            raise ValueError("map_tokens must be [B,L,D] with L > 0")
        if agent_tokens.shape[0] != ego_token.shape[0] or map_tokens.shape[0] != ego_token.shape[0]:
            raise ValueError("ego, agent, and map tokens must share batch size")
        if agent_tokens.shape[2] != ego_token.shape[1] or map_tokens.shape[2] != ego_token.shape[1]:
            raise ValueError("all token embeddings must share hidden dimension")
        if interaction_feats.shape != (*agent_tokens.shape[:2], INTERACTION_FEATURE_DIM):
            raise ValueError(
                f"interaction_feats must be [B,N,{INTERACTION_FEATURE_DIM}]"
            )
        if valid_agents.shape != agent_tokens.shape[:2]:
            raise ValueError("valid_agents must be [B,N]")
        if valid_map_tokens is not None and valid_map_tokens.shape != map_tokens.shape[:2]:
            raise ValueError("valid_map_tokens must be [B,L]")

        risk_aware_agents = agent_tokens + self.risk_embedding(interaction_feats)
        query = ego_token.unsqueeze(1)
        key_value = torch.cat((risk_aware_agents, map_tokens), dim=1)
        map_valid = (
            torch.ones(
                map_tokens.shape[:2], dtype=torch.bool, device=map_tokens.device
            )
            if valid_map_tokens is None
            else valid_map_tokens.bool()
        )
        valid_tokens = torch.cat((valid_agents.bool(), map_valid), dim=1)
        if not bool(valid_tokens.any(dim=1).all()):
            raise ValueError("every sample needs at least one valid agent or map token")

        fused_feature, attention_weights = self.cross_attention(
            query=query,
            key=key_value,
            value=key_value,
            key_padding_mask=~valid_tokens,
            need_weights=return_attention,
            average_attn_weights=False,
        )
        return self.output_norm(fused_feature.squeeze(1)), attention_weights


class SceneEncoder(nn.Module):
    """Build ego-conditioned interaction and map features for planning."""

    def __init__(
        self,
        state_dim: int,
        map_dim: int,
        hidden_dim: int,
        interaction_heads: int = 4,
        future_steps: int = 30,
        dt: float = 0.1,
        reference_length: float = 35.0,
        conflict_radius: float = 2.2,
    ) -> None:
        super().__init__()
        self.ego_encoder = SequenceEncoder(state_dim, hidden_dim)
        self.agent_encoder = SequenceEncoder(state_dim, hidden_dim)
        self.map_encoder = MapEncoder(map_dim, hidden_dim)
        self.future_steps = int(future_steps)
        self.dt = float(dt)
        self.reference_length = float(reference_length)
        self.conflict_radius = float(conflict_radius)
        self.intersection_interaction_encoder = IntersectionInteractionEncoder(
            hidden_dim=hidden_dim,
            heads=interaction_heads,
        )
        self.agent_agent_fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.agent_map_fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(
        self,
        ego: torch.Tensor,
        neighbors: torch.Tensor,
        map_lanes: torch.Tensor,
        *,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        if ego.ndim != 3:
            raise ValueError(f"ego must be [B,H,F], got {tuple(ego.shape)}")
        if neighbors.ndim != 4:
            raise ValueError(
                f"neighbors must be [B,N,H,F], got {tuple(neighbors.shape)}"
            )

        batch_size, agent_count, history_steps, state_dim = neighbors.shape
        ego_token = self.ego_encoder(ego)

        flat_neighbors = neighbors.reshape(
            batch_size * agent_count, history_steps, state_dim
        )
        flat_tokens = self.agent_encoder(flat_neighbors).reshape(
            batch_size, agent_count, -1
        )
        valid_agents = neighbors.abs().sum(dim=(2, 3)) > 1e-6

        map_token, map_tokens, valid_map_tokens = self.map_encoder(map_lanes)

        interaction = build_interaction_features(
            ego,
            neighbors,
            map_lanes,
            future_steps=self.future_steps,
            dt=self.dt,
            conflict_radius=self.conflict_radius,
        )
        agent_context, attention_weights = self.intersection_interaction_encoder(
            ego_token,
            flat_tokens,
            map_tokens,
            interaction,
            valid_agents,
            valid_map_tokens,
            return_attention=return_attention,
        )

        agent_agent = self.agent_agent_fusion(
            torch.cat((ego_token, agent_context), dim=-1)
        )
        agent_map = self.agent_map_fusion(
            torch.cat((ego_token, map_token), dim=-1)
        )

        tokens = {
            "ego_token": ego_token,
            "agent_tokens": flat_tokens,
            "map_token": map_token,
            "map_tokens": map_tokens,
            "valid_map_tokens": valid_map_tokens,
            "interaction": interaction,
            "agent_context": agent_context,
            "valid_agents": valid_agents,
        }
        if attention_weights is not None:
            tokens["attention_weights"] = attention_weights
        return agent_map, agent_agent, tokens
