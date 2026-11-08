"""Checks for augment.py.

1. Frame convention: features of a synthetic world computed (with preprocess.py's formulas)
   from ego pose A, transformed by transform_state(dy, dth), must equal the features computed
   directly from pose B = A moved by dy to its left and rotated by dth.
2. No-op: probability 0 / offsets 0 leave states and actions unchanged.
3. Sign: an ego moved left of a straight route gets a rightward (negative) steering correction.
4. Real batch from packed val data: finite outputs, padding stays zero, correction statistics.

Usage: python test_augment.py
"""
import os

import numpy as np
import torch

from augment import StrongBCAugment, transform_state, lookahead_index, pure_pursuit


def features(pos, h, agents_xy, agents_v, agents_h, lanes, route, goal):
    c, s = np.cos(h), np.sin(h)
    R = np.array([[c, s], [-s, c]])  # preprocess.py rot_matrix
    tf = lambda p: (R @ (p - pos).T).T
    wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
    agents = np.zeros((15, 10))
    agents[:5, 0:2] = tf(agents_xy)
    agents[:5, 2:4] = (R @ agents_v.T).T
    agents[:5, 4] = wrap(agents_h - h)
    agents[:5, 5:7] = [4.5, 2.0]
    agents[:5, 7] = 1
    lanes_f = np.zeros((50, 2)); lanes_f[:40] = tf(lanes)
    g = R @ (goal - pos)
    rules = np.concatenate([[np.linalg.norm(g)], g / np.linalg.norm(g), [12.0, 1.0, 0, 0, 1, 0]])
    to = lambda a: torch.tensor(a, dtype=torch.float64)[None]
    return {"ego": to([8.0, 0.3, 0.05]), "agents": to(agents), "lanes": to(lanes_f),
            "crosswalks": torch.zeros(1, 10, 2, dtype=torch.float64), "route": to(tf(route)), "rules": to(rules)}


def test_frame_convention():
    rng = np.random.default_rng(0)
    for _ in range(100):
        posA, hA = rng.uniform(-50, 50, 2), rng.uniform(-np.pi, np.pi)
        dy, dth = rng.uniform(-2, 2), rng.uniform(-0.3, 0.3)
        posB = posA + np.array([-np.sin(hA), np.cos(hA)]) * dy  # dy to the left of A
        hB = hA + dth
        world = (rng.uniform(-40, 40, (5, 2)), rng.uniform(-10, 10, (5, 2)), rng.uniform(-np.pi, np.pi, 5),
                 rng.uniform(-40, 40, (40, 2)), rng.uniform(-40, 40, (10, 2)), rng.uniform(-80, 80, 2))
        fa, fb = features(posA, hA, *world), features(posB, hB, *world)
        out = transform_state(fa, torch.tensor([dy], dtype=torch.float64), torch.tensor([dth], dtype=torch.float64))
        for k in fb:
            assert torch.allclose(out[k], fb[k], atol=1e-9), (k, (out[k] - fb[k]).abs().max())
    print("frame convention: OK (100 random worlds/poses)")


def test_noop_and_sign():
    st = features(np.zeros(2), 0.0, np.ones((5, 2)) * 10, np.zeros((5, 2)), np.zeros(5),
                  np.ones((40, 2)), np.stack([np.arange(1, 11) * 4.0, np.zeros(10)], 1), np.array([60.0, 0]))
    st = {k: v.float() for k, v in st.items()}
    action = torch.tensor([[0.5, 0.01]])
    aug = StrongBCAugment(torch.zeros(3), 0.0, 0.0)
    s2, a2 = aug(st, action)
    assert all(torch.equal(s2[k], st[k]) for k in st) and torch.equal(a2, action)
    out = transform_state(st, torch.zeros(1), torch.zeros(1))
    assert all(torch.allclose(out[k], st[k], atol=1e-6) for k in st)
    idx, ok = lookahead_index(st["route"], 6.0)
    k0 = pure_pursuit(st["route"], idx)
    k1 = pure_pursuit(transform_state(st, torch.tensor([1.0]), torch.zeros(1))["route"], idx)
    assert ok.item() and abs(k0.item()) < 1e-9 and k1.item() < 0, (k0, k1)
    k2 = pure_pursuit(transform_state(st, torch.zeros(1), torch.tensor([0.1]))["route"], idx)
    assert k2.item() < 0  # heading turned left -> steer right
    print(f"no-op: OK; sign: 1 m left -> curvature {k1.item():.4f}, 0.1 rad left -> {k2.item():.4f} (both steer right)")


def test_real_batch():
    import sys
    sys.argv = sys.argv[:1]
    from train_fast import PackedData
    data = PackedData(os.path.expanduser("~/WaymoOfflineAgent/data/packed/cql_val"))
    idx = np.random.default_rng(0).choice(data.n, 20000, replace=False)
    st, action = data.states(idx, "cpu"), data.get("action", idx, "cpu")
    g = torch.Generator(); g.manual_seed(0)
    aug = StrongBCAugment(st["ego"].mean(0), 0.5, 1.0, 1.0, 0.1, generator=g)
    s2, a2 = aug(st, action)
    assert all(torch.isfinite(v).all() for v in s2.values()) and torch.isfinite(a2).all()
    for k in ("agents", "lanes", "crosswalks"):
        pad = (st[k] == 0).all(-1)
        assert (s2[k][pad] == 0).all(), k
    changed = (s2["route"] != st["route"]).any(-1).any(-1)
    d = (a2[:, 1] - action[:, 1])[changed]
    print(f"real batch: perturbed {changed.float().mean():.1%} of samples (rest slow / no lookahead); "
          f"steering change |mean| {d.abs().mean():.4f}, p95 {d.abs().quantile(.95):.4f}, "
          f"expert |steer| mean {action[:, 1].abs().mean():.4f}; "
          f"ego dropped {(s2['ego'][:, 1] != st['ego'][:, 1]).float().mean():.1%}; accel target unchanged: "
          f"{torch.equal(a2[:, 0], action[:, 0])}")


if __name__ == "__main__":
    test_frame_convention()
    test_noop_and_sign()
    test_real_batch()
