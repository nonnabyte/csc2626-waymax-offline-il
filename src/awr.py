"""Arm 5: reward-weighted BC as advantage-weighted regression (Peng et al. 2019, AWR).

Return-to-go G_t = sum_{k=t}^{89} gamma^(k-t) r_k over each scenario's 90 logged steps, with the
upstream stage 3.1 reward (precomputed at packing) and gamma = TrainingConfig.gamma (0.95);
the log ends at t = 89, so G is truncated there. V(s) regresses G (value net = the shared
StructuredMLP backbone + a critic-style head) and the advantage is A = G - V(s). Plain
return weights are not used: the reward is mostly speed (corr 0.88 on val) and 76% of the
variance of G is between scenarios, so exp(G / tau) would mostly upweight fast scenarios.

BC weight per sample: w = min(exp(A / (tau * std(A))), max_weight); loss = mean(w * l), with l
the per-sample upstream WeightedMSELoss term, so w = 1 gives the upstream loss.
"""
import torch
import torch.nn as nn

import policy

N_STEPS = 90


def returns_to_go(reward, gamma):
    """reward: (n_scenarios * 90,) in scenario-major, timestep order -> G of the same shape."""
    r = reward.reshape(-1, N_STEPS)
    g = torch.zeros_like(r)
    acc = torch.zeros(r.shape[0], dtype=r.dtype)
    for t in range(N_STEPS - 1, -1, -1):
        acc = r[:, t] + gamma * acc
        g[:, t] = acc
    return g.reshape(-1)


class ValueNet(nn.Module):
    def __init__(self, config, width=policy.BASE_WIDTH, depth=policy.BASE_DEPTH):
        super().__init__()
        self.backbone = policy.sized_critic(config, width, depth).backbone
        self.head = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, state_dict):
        return self.head(self.backbone(state_dict)).squeeze(-1)


def per_sample_weighted_mse(loss_fn, pred, true, dim_weights=None):
    """Per-sample terms of upstream WeightedMSELoss (its forward is their mean). dim_weights
    (accel, steering) scales each action dimension's squared error (None = upstream)."""
    ai = torch.clamp(torch.bucketize(true[:, 0].contiguous(), loss_fn.accel_bins) - 1, 0, loss_fn.weights.shape[0] - 1)
    si = torch.clamp(torch.bucketize(true[:, 1].contiguous(), loss_fn.steer_bins) - 1, 0, loss_fn.weights.shape[1] - 1)
    sq = (pred - true) ** 2
    if dim_weights is not None:
        sq = sq * dim_weights
    return (loss_fn.weights[ai, si].unsqueeze(1) * sq).mean(1)


def awr_weights(adv, adv_std, tau, max_weight):
    return torch.clamp(torch.exp(adv / (tau * adv_std)), max=max_weight)
