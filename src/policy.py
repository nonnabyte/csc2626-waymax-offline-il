"""The shared policy for all arms: the upstream stage 3.1 CQL Actor, resizable.

The upstream StructuredMLP backbone is Linear(in, 256) -> GELU -> LayerNorm, then one more
256-wide block (depth 2), and the Actor/Critic heads read its 256-dim output. sized_actor /
sized_critic rebuild the backbone with `depth` blocks of `width` units and resize the heads
to match (critic Q-head hidden layer = width). width=256, depth=2 is exactly upstream.

The deterministic action is the one upstream evaluation uses for CQL:
tanh(mean) * action_scale + action_bias.
"""
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "WaymoOfflineRL"))
from src.stage_3_1_structured_mlp_cql.networks import Actor, Critic

BASE_WIDTH, BASE_DEPTH = 256, 2
ARCHS = ("mlp", "transformer")


class SceneTransformer(nn.Module):
    """Drop-in replacement for the StructuredMLP backbone (same state dict in, (B, width) out).

    Every entity becomes a token: ego (3), each of the 15 agents (10), 50 lane points (2),
    10 crosswalk points (2), 10 route points (2) and the rule vector (9). Each group has its own
    linear embedding; a learned embedding per token slot encodes the group and the slot's rank
    (lists are distance- or route-ordered). A pre-norm Transformer encoder at the size of the
    upstream stage 2.7 Transformer BC (d_model 128, 4 heads, 3 layers, feed-forward 512, dropout
    0.1) mixes the tokens; the ego token's output is projected to `width` (Linear, GELU,
    LayerNorm, as the MLP blocks end), so the Actor/Critic heads are unchanged.
    """

    def __init__(self, config, width=BASE_WIDTH, d_model=128, nhead=4, layers=3, ff=512, dropout=0.1):
        super().__init__()
        self.groups = [("ego", 3, 1), ("agents", 10, config.num_closest_agents),
                       ("lanes", 2, config.num_closest_map_points), ("crosswalks", 2, config.num_closest_crosswalk_points),
                       ("route", 2, config.num_future_waypoints), ("rules", 9, 1)]
        self.embed = nn.ModuleDict({k: nn.Linear(d, d_model) for k, d, _ in self.groups})
        self.slot = nn.Parameter(torch.zeros(1, sum(n for _, _, n in self.groups), d_model))
        nn.init.normal_(self.slot, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, nhead, ff, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, width), nn.GELU(), nn.LayerNorm(width))
        self.total_input_dim = sum(d * n for _, d, n in self.groups)

    def forward(self, state_dict):
        b = state_dict["ego"].shape[0]
        toks = [self.embed[k](state_dict[k].reshape(b, n, d)) for k, d, n in self.groups]
        h = self.encoder(torch.cat(toks, dim=1) + self.slot)
        return self.out(h[:, 0])


def _body(in_dim, width, depth):
    layers = []
    for i in range(depth):
        layers += [nn.Linear(in_dim if i == 0 else width, width), nn.GELU(), nn.LayerNorm(width)]
    return nn.Sequential(*layers)


def sized_actor(config, width=BASE_WIDTH, depth=BASE_DEPTH, arch="mlp"):
    assert arch in ARCHS, arch
    actor = Actor(config)
    if arch == "transformer":  # depth is ignored: the encoder size is fixed (SceneTransformer)
        actor.backbone = SceneTransformer(config, width)
        actor.mean_head = nn.Linear(width, config.action_dim)
        actor.log_std_head = nn.Linear(width, config.action_dim)
        return actor
    if (width, depth) != (BASE_WIDTH, BASE_DEPTH):
        actor.backbone.mlp_body = _body(actor.backbone.total_input_dim, width, depth)
        actor.mean_head = nn.Linear(width, config.action_dim)
        actor.log_std_head = nn.Linear(width, config.action_dim)
    return actor


def sized_critic(config, width=BASE_WIDTH, depth=BASE_DEPTH):
    critic = Critic(config)
    if (width, depth) != (BASE_WIDTH, BASE_DEPTH):
        critic.backbone.mlp_body = _body(critic.backbone.total_input_dim, width, depth)
        q_in = width + config.action_dim
        critic.q1_head = nn.Sequential(nn.Linear(q_in, width), nn.ReLU(), nn.Linear(width, 1))
        critic.q2_head = nn.Sequential(nn.Linear(q_in, width), nn.ReLU(), nn.Linear(width, 1))
    return critic


def deterministic_action(actor, state_dict):
    mean, _ = actor(state_dict)
    return torch.tanh(mean) * actor.action_scale + actor.action_bias


def n_params(module):
    return sum(p.numel() for p in module.parameters())
