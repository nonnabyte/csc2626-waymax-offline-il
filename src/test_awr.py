"""Checks for awr.py.

1. returns_to_go equals a direct sum_k gamma^k r_{t+k} per scenario.
2. per_sample_weighted_mse(...).mean() equals upstream WeightedMSELoss on real val actions, and
   with dim_weights (1, k) it is the accel-error loss plus k x the steering-error loss.
3. awr_weights: exp(A / (tau std)) clipped at max_weight; 1 when tau is huge.
4. On packed cql_val with the real rewards: G is finite, G_89 = r_89, and G_t = r_t + gamma G_{t+1}.

Usage: python test_awr.py
"""
import os, sys

import numpy as np
import torch

sys.argv = sys.argv[:1]
from train_fast import PackedData, PACKED, TrainingConfig, WeightedMSELoss
import awr


def test_returns():
    g = torch.Generator().manual_seed(0)
    r = torch.randn(7 * awr.N_STEPS, generator=g, dtype=torch.float64)
    G = awr.returns_to_go(r, 0.9).reshape(7, -1)
    R = r.reshape(7, -1)
    for s in range(7):
        for t in (0, 13, 88, 89):
            want = sum(0.9 ** (k - t) * R[s, k] for k in range(t, awr.N_STEPS))
            assert abs(G[s, t] - want) < 1e-9
    print("returns_to_go: OK")


def test_loss_and_weights():
    val = PackedData(os.path.join(PACKED, "cql_val"))
    loss_fn = WeightedMSELoss("/w/20262/mnonna/ckpt/derived/action_weights_stage_2_6.pt")
    true = val.fields["action"][:50000]
    pred = true + torch.randn_like(true) * torch.tensor([1.0, 0.05])
    a, b = awr.per_sample_weighted_mse(loss_fn, pred, true).mean(), loss_fn(pred, true)
    assert torch.allclose(a, b, rtol=1e-5), (a, b)
    # dim_weights: (1, 1) is the upstream loss; (1, k) = accel-only error + k x steering-only error
    dw = lambda k: torch.tensor([1.0, k])
    assert torch.allclose(awr.per_sample_weighted_mse(loss_fn, pred, true, dw(1.0)).mean(), b, rtol=1e-5)
    acc_only, steer_only = torch.stack([pred[:, 0], true[:, 1]], 1), torch.stack([true[:, 0], pred[:, 1]], 1)
    for k in (10.0, 1000.0):
        want = loss_fn(acc_only, true) + k * loss_fn(steer_only, true)
        got = awr.per_sample_weighted_mse(loss_fn, pred, true, dw(k)).mean()
        assert torch.allclose(got, want, rtol=1e-4), (k, got, want)
    adv = torch.randn(1000) * 3
    w = awr.awr_weights(adv, 3.0, 0.5, 20.0)
    assert torch.allclose(w, torch.clamp(torch.exp(adv / 1.5), max=20.0)) and w.max() <= 20.0
    assert (awr.awr_weights(adv, 3.0, 1e9, 20.0) == 1.0).all()
    G = awr.returns_to_go(val.fields["reward"], TrainingConfig().gamma).reshape(-1, awr.N_STEPS)
    R = val.fields["reward"].reshape(-1, awr.N_STEPS)
    assert torch.isfinite(G).all() and torch.equal(G[:, -1], R[:, -1])
    assert torch.allclose(G[:, :-1], R[:, :-1] + TrainingConfig().gamma * G[:, 1:], atol=1e-5)
    print(f"weighted loss == WeightedMSELoss ({a.item():.6f} vs {b.item():.6f}), weights, real-reward returns: OK")


if __name__ == "__main__":
    test_returns()
    test_loss_and_weights()
