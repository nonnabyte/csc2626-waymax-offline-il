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


def _body(in_dim, width, depth):
    layers = []
    for i in range(depth):
        layers += [nn.Linear(in_dim if i == 0 else width, width), nn.GELU(), nn.LayerNorm(width)]
    return nn.Sequential(*layers)


def sized_actor(config, width=BASE_WIDTH, depth=BASE_DEPTH):
    actor = Actor(config)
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
