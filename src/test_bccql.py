"""Checks for bccql.py (CPU, random batches with the real feature shapes).

1. bc_q_weight=None reproduces upstream CQLTrainer.train_step exactly: same initial weights,
   same RNG, 5 steps -> identical actor / critic / target / log_alpha parameters and losses.
2. The BC term: 0 when the actor's tanh(mean) equals the normalized expert action, and equal
   to the hand-computed value otherwise; lambda uses mean |Q|.
3. With bc_q_weight set, many steps on one fixed batch pull the deterministic action toward
   the expert action (the BC term is wired into the actor update), in both bc_modes.
4. bc_mode fixed with bc_weight 0 reproduces upstream train_step exactly (the actor loss is the
   upstream one plus bc_weight x BC, and the extra deterministic forward uses no RNG).
5. The gradient-norm diagnostic (every 200 steps) changes nothing: diagnostic on every step vs
   never -> identical parameters.

Usage: python test_bccql.py
"""
import os, sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "WaymoOfflineRL"))
from src.shared.utils import TrainingConfig
from src.stage_3_1_structured_mlp_cql.cql_trainer import CQLTrainer
from bccql import BCCQLTrainer
import policy

SHAPES = {"ego": (3,), "agents": (15, 10), "lanes": (50, 2), "crosswalks": (10, 2), "route": (10, 2), "rules": (9,)}


def batch(n, g):
    s = {k: torch.randn((n,) + v, generator=g) for k, v in SHAPES.items()}
    s2 = {k: torch.randn((n,) + v, generator=g) for k, v in SHAPES.items()}
    a = torch.stack([torch.rand(n, generator=g) * 18 - 10, torch.rand(n, generator=g) * 1.6 - 0.8], 1)
    return s, a, torch.randn(n, generator=g), s2, (torch.rand(n, generator=g) < 0.1).float()


def params(t):
    return [p.detach().clone() for m in (t.actor, t.critic, t.critic_target) for p in m.parameters()] + [t.log_alpha.detach().clone()]


def config():
    c = TrainingConfig(); c.device = "cpu"; c.learning_rate = 1e-4
    return c


def test_upstream_equivalence():
    torch.manual_seed(0); up = CQLTrainer(config(), "cpu")
    torch.manual_seed(0); ours = BCCQLTrainer(config(), "cpu", bc_q_weight=None)
    assert all(torch.equal(a, b) for a, b in zip(params(up), params(ours)))
    g = torch.Generator().manual_seed(1)
    for step in range(5):
        b = batch(64, g)
        torch.manual_seed(100 + step); lu = up.train_step(b)
        torch.manual_seed(100 + step); lo = ours.train_step(b)
        for k in lu:
            assert float(lu[k]) == float(lo[k]), (step, k, lu[k], lo[k])
    assert all(torch.equal(a, b) for a, b in zip(params(up), params(ours)))
    print("bc_q_weight=None == upstream train_step: OK (5 steps, all parameters identical)")


def test_bc_term():
    torch.manual_seed(0); t = BCCQLTrainer(config(), "cpu")
    g = torch.Generator().manual_seed(2)
    s, a, r, s2, d = batch(32, g)
    with torch.no_grad():
        mean, _ = t.actor(s)
    target = (a - t.actor.action_bias) / t.actor.action_scale
    manual = ((torch.tanh(mean) - target) ** 2).sum(-1).mean()
    a_det = torch.tanh(mean) * t.actor.action_scale + t.actor.action_bias  # the action whose BC loss is 0
    assert torch.allclose(policy.deterministic_action(t.actor, s), a_det, atol=1e-6)
    torch.manual_seed(3); out = t.train_step((s, a, r, s2, d))
    assert abs(out["bc_loss"] - manual.item()) < 1e-5, (out["bc_loss"], manual.item())
    torch.manual_seed(0); t = BCCQLTrainer(config(), "cpu")
    torch.manual_seed(3); out0 = t.train_step((s, a_det, r, s2, d))
    assert out0["bc_loss"] < 1e-10
    print(f"BC term: OK (hand-computed {manual.item():.4f}, 0 at the actor's own action)")


def test_fixed_zero_weight():
    torch.manual_seed(0); up = CQLTrainer(config(), "cpu")
    torch.manual_seed(0); ours = BCCQLTrainer(config(), "cpu", bc_mode="fixed", bc_weight=0.0)
    g = torch.Generator().manual_seed(1)
    for step in range(5):
        b = batch(64, g)
        torch.manual_seed(100 + step); lu = up.train_step(b)
        torch.manual_seed(100 + step); lo = ours.train_step(b)
        for k in lu:
            assert float(lu[k]) == float(lo[k]), (step, k, lu[k], lo[k])
    assert all(torch.equal(a, b) for a, b in zip(params(up), params(ours)))
    print("bc_mode fixed, bc_weight 0 == upstream train_step: OK (5 steps, all parameters identical)")


def test_rl_weight_zero():
    """rl_weight 0: the actor step is the BC term's alone (no dependence on the critic)."""
    outs = []
    for scale in (1.0, 50.0):
        torch.manual_seed(0); t = BCCQLTrainer(config(), "cpu", bc_mode="fixed", bc_weight=100.0, rl_weight=0.0)
        with torch.no_grad():
            for prm in t.critic.parameters():
                prm.mul_(scale)  # a very different critic must not change the actor
        g = torch.Generator().manual_seed(1)
        for step in range(3):
            torch.manual_seed(100 + step); t.train_step(batch(64, g))
        outs.append([prm.clone() for prm in t.actor.parameters()])
    assert all(torch.equal(a, b) for a, b in zip(*outs))
    print("rl_weight 0: actor update independent of the critic: OK")


def test_diagnostic_noop():
    runs = []
    for every in (True, False):
        torch.manual_seed(0); t = BCCQLTrainer(config(), "cpu", bc_mode="fixed", bc_weight=10.0)
        g = torch.Generator().manual_seed(5)
        for step in range(5):
            t.n_steps = 199 if every else 0  # 199 -> step 200 runs the diagnostic
            torch.manual_seed(200 + step); out = t.train_step(batch(64, g))
        runs.append(params(t))
        if every:
            assert out["grad_rl"] > 0 and out["grad_bc"] > 0, out
            diag = out
    assert all(torch.equal(a, b) for a, b in zip(*runs))
    print(f"gradient diagnostic: OK (no effect on parameters; grad_rl {diag['grad_rl']:.3g}, grad_bc {diag['grad_bc']:.3g})")


def test_bc_pull():
    for kw in (dict(bc_q_weight=2.5), dict(bc_mode="fixed", bc_weight=10.0)):
        _bc_pull(kw)


def _bc_pull(kw):
    torch.manual_seed(0); c = config(); c.learning_rate = 1e-3; t = BCCQLTrainer(c, "cpu", **kw)
    g = torch.Generator().manual_seed(4)
    b = batch(128, g)
    err = lambda: ((policy.deterministic_action(t.actor, b[0]) - b[1]) / t.actor.action_scale).pow(2).sum(-1).mean().item()
    e0 = err()
    for i in range(300):
        torch.manual_seed(i); t.train_step(b)
    e1 = err()
    assert e1 < 0.5 * e0, (e0, e1)
    print(f"BC pull {kw}: OK (normalized action error {e0:.3f} -> {e1:.3f} in 300 steps)")


if __name__ == "__main__":
    test_upstream_equivalence()
    test_bc_term()
    test_bc_pull()
    test_fixed_zero_weight()
    test_rl_weight_zero()
    test_diagnostic_noop()
