"""Tests for the timing-free route (spatial_route.py).

Unit tests: no timing information (same path driven at different speeds gives the same route),
straight-line geometry, extension past the end along the final heading, projection of an off-path
ego, ego-frame rotation, progress. Consistency (--packed): FastFeaturizer(route_mode="spatial") at
the logged states must reproduce route_spatial.bin of cql_val for the first --num val scenarios.

Usage: python test_spatial_route.py [--packed --num 50]
"""
import argparse, os, sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "third_party", "WaymoOfflineRL"))
import spatial_route as sr

I = np.eye(2)


def unit():
    # straight path along +x, 1 m/step; the same path with a long stop in the middle
    fast = np.stack([np.arange(60.0), np.zeros(60)], 1)
    slow = np.concatenate([fast[:20], np.repeat(fast[20:21], 30, 0), fast[20:]])
    for path in (fast, slow):
        r = sr.route_points(*sr.logged_path(path, np.ones(len(path), bool), np.zeros(len(path))), [10.0, 0.0], I)
        assert np.allclose(r[:, 0], sr.DISTANCES) and np.allclose(r[:, 1], 0), r
    # past the end (path ends at x=59): continues straight along the final yaw (+y here)
    yaw = np.zeros(60); yaw[-1] = np.pi / 2
    r = sr.route_points(*sr.logged_path(fast, np.ones(60, bool), yaw), [55.0, 0.0], I)
    assert np.allclose(r[0], [4.0, 1.0]), r[0]          # s = 60 -> end (59,0) + 1 m along +y
    assert np.allclose(r[-1], [4.0, 96.0]), r[-1]       # s = 155 -> 96 m past the end
    # off-path ego projects onto the path
    r = sr.route_points(*sr.logged_path(fast, np.ones(60, bool), np.zeros(60)), [10.0, 2.0], I)
    assert np.allclose(r[0], [5.0, -2.0]), r[0]
    # ego frame: heading +90 deg, rot = [[c, s], [-s, c]] -> world +x is ego -y
    h = np.pi / 2
    rot = np.array([[np.cos(h), np.sin(h)], [-np.sin(h), np.cos(h)]])
    r = sr.route_points(*sr.logged_path(fast, np.ones(60, bool), np.zeros(60)), [10.0, 0.0], rot)
    assert np.allclose(r[0], [0.0, -5.0], atol=1e-5), r[0]
    # invalid steps are dropped, stationary path extends from the single point
    r = sr.route_points(*sr.logged_path(np.zeros((5, 2)), np.ones(5, bool), np.zeros(5)), [0.0, 0.0], I)
    assert np.allclose(r[:, 0], sr.DISTANCES)
    assert sr.route_progress(fast, [29.5, 3.0]) == 29.5 / 59 and sr.route_progress(np.zeros((3, 2)), [0, 0]) is None
    print("unit tests: OK")


def consistency(num):
    import json, jax  # noqa: F401
    from src.shared.utils import construct_state_from_npz, TrainingConfig
    from fast_features import FastFeaturizer
    cfg = TrainingConfig()
    pack = os.path.expanduser("~/WaymoOfflineAgent/data/packed/cql_val")
    n = json.load(open(os.path.join(pack, "meta.json")))["n_samples"]
    packed = np.memmap(os.path.join(pack, "route_spatial.bin"), np.float32, "r", shape=(n, len(sr.DISTANCES), 2))
    ids = open(os.path.join(pack, "scenario_ids.txt")).read().split()
    offsets = np.load(os.path.join(pack, "offsets.npy"))
    worst = 0.0
    for i, sid in enumerate(ids[:num]):
        data = np.load(os.path.join(cfg.val_data_dir, sid + ".npz"), allow_pickle=True)
        state = construct_state_from_npz(data)
        f = FastFeaturizer(state, data["map_data"].item(), cfg, variant="unified", route_mode="spatial")
        for ts in range(90):
            worst = max(worst, float(np.abs(f(state.replace(timestep=ts))["route"] - packed[offsets[i] + ts]).max()))
    print(f"featurizer vs packed route_spatial, {num} val scenarios x 90 steps: max |diff| {worst:.2e}")
    assert worst < 1e-3


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--packed", action="store_true")
    p.add_argument("--num", type=int, default=50)
    a = p.parse_args()
    unit()
    if a.packed:
        consistency(a.num)
