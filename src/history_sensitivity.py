"""How much does a policy rely on the ego motion history (ego accel, yaw_rate: finite differences
to t-1)? Copycat check for ego dropout, on packed val samples, open loop.

For each run, on moving samples (speed >= 2 m/s; steering does nothing at standstill): median
absolute action error (accel, steer) with the real history, with the history set to its
training mean (= what ego dropout feeds), and with the history shuffled across samples; plus the
correlation of the predicted and the expert action with the history input it would copy
(accel action vs ego accel, steer action vs yaw_rate / speed).

Usage: python history_sensitivity.py RUN [RUN ...]   (run names in /w/20262/mnonna/ckpt/runs, 256x4 actors)
"""
import os, sys

import numpy as np
import torch

sys.argv, RUNS = sys.argv[:1], sys.argv[1:]
from train_fast import PackedData, TrainingConfig
import policy

N, WIDTH, DEPTH = 50000, 256, 4
RUN_ROOT = "/w/20262/mnonna/ckpt/runs"


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def main():
    data = PackedData(os.path.expanduser("~/WaymoOfflineAgent/data/packed/cql_val"))
    idx = np.random.default_rng(0).choice(data.n, N, replace=False)
    st, expert = data.states(idx, "cpu"), data.get("action", idx, "cpu").numpy()
    ego = st["ego"].numpy()
    moving = ego[:, 0] >= 2.0
    curv_hist = ego[:, 2] / np.maximum(ego[:, 0], 1.0)  # yaw_rate / speed ~ last step's curvature
    print(f"expert action vs its own history: corr(accel, ego accel) {corr(expert[moving, 0], ego[moving, 1]):.3f}, "
          f"corr(steer, yaw_rate/speed) {corr(expert[moving, 1], curv_hist[moving]):.3f}")
    perm = torch.from_numpy(np.random.default_rng(1).permutation(N))
    print(f"{'run':28s} {'mae acc':>8s} {'mae str':>8s} | {'mean-hist acc':>13s} {'str':>8s} | "
          f"{'shuf-hist acc':>13s} {'str':>8s} | {'corr acc':>8s} {'corr str':>8s}")
    for run in RUNS:
        d = os.path.join(RUN_ROOT, run)
        config = TrainingConfig()
        config.state_stats_structured_path = os.path.join(d, "state_stats_structured.pt")
        config.device = "cpu"
        stats = torch.load(config.state_stats_structured_path, weights_only=True)
        actor = policy.sized_actor(config, WIDTH, DEPTH)
        actor.load_state_dict(torch.load(os.path.join(d, "model.pth"), map_location="cpu")["actor_state_dict"])
        actor.eval()

        def predict(s):
            s = {k: (v - stats["mean"][k]) / stats["std"][k] for k, v in s.items()}
            with torch.no_grad():
                return policy.deterministic_action(actor, s).numpy()

        def err(p):
            return np.median(np.abs(p - expert)[moving], 0)

        ego_t = st["ego"]
        mean_hist = ego_t.clone(); mean_hist[:, 1:] = stats["mean"]["ego"][1:]
        shuf_hist = ego_t.clone(); shuf_hist[:, 1:] = ego_t[perm, 1:]
        p = predict(st)
        m0, m1, m2 = err(p), err(predict({**st, "ego": mean_hist})), err(predict({**st, "ego": shuf_hist}))
        print(f"{run:28s} {m0[0]:8.4f} {m0[1]:8.5f} | {m1[0]:13.4f} {m1[1]:8.5f} | {m2[0]:13.4f} {m2[1]:8.5f} | "
              f"{corr(p[moving, 0], ego[moving, 1]):8.3f} {corr(p[moving, 1], curv_hist[moving]):8.3f}")


if __name__ == "__main__":
    main()
