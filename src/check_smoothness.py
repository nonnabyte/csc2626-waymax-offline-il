"""Open-loop action smoothness: is the closed-loop jerk gap a property of the policies?

On val samples taken in order within each scenario (consecutive 0.1 s steps of the logged
drive), the policy's action at each step, with inputs as at evaluation (ego accel / yaw_rate as
the training mean for the ego-dropout-1.0 runs). Prints mean |a_t+1 - a_t| / 0.1 for accel
(m/s^3) and steering (1/m/s), for each run and for the logged expert actions.
Usage: python check_smoothness.py RUN [RUN ...]
"""
import json, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "WaymoOfflineRL"))
from src.shared.utils import TrainingConfig
import policy

PACKED = os.path.expanduser("~/WaymoOfflineAgent/data/packed/cql_val")
RUNS = "/w/20262/mnonna/ckpt/runs"


def main(runs):
    meta = json.load(open(os.path.join(PACKED, "meta.json")))
    n = meta["n_samples"]
    f = {k: np.memmap(os.path.join(PACKED, f"{k}.bin"), m["dtype"], "r", shape=tuple([n] + m["shape"]))
         for k, m in meta["fields"].items()}
    offsets = np.load(os.path.join(PACKED, "offsets.npy"))
    scen = np.random.default_rng(0).choice(len(offsets) - 1, 300, replace=False)
    idx = np.concatenate([np.arange(offsets[i], offsets[i + 1]) for i in np.sort(scen)])
    same = np.concatenate([np.r_[np.ones(offsets[i + 1] - offsets[i] - 1, bool), False] for i in np.sort(scen)])[:-1]
    ts = np.asarray(f["timestep"][idx])
    same &= np.diff(ts) == 1  # consecutive steps only
    keys = [k for k in meta["fields"] if k not in ("action", "reward", "timestep")]
    raw = {k: torch.from_numpy(np.asarray(f[k][idx])) for k in keys}
    rate = lambda a: (np.abs(np.diff(a[:, 0]))[same].mean() / 0.1, np.abs(np.diff(a[:, 1]))[same].mean() / 0.1)
    print(f"{same.sum()} consecutive pairs from 300 val scenarios")
    print(f"  expert actions: accel {rate(np.asarray(f['action'][idx]))[0]:.2f} m/s^3, steer {rate(np.asarray(f['action'][idx]))[1]:.4f}")
    for run in runs:
        config = TrainingConfig(); config.device = "cpu"
        d = os.path.join(RUNS, run)
        args = json.load(open(os.path.join(d, "run_args.json")))
        stats = torch.load(os.path.join(d, "state_stats_structured.pt"), weights_only=True)
        model = policy.sized_actor(config, 256, 4)
        model.load_state_dict(torch.load(os.path.join(d, "model.pth"), map_location="cpu")["actor_state_dict"])
        model.eval()
        st = dict(raw)
        if args.get("ego_dropout", 0.0) == 1.0:
            e = raw["ego"].clone(); e[:, 1:] = stats["mean"]["ego"][1:]; st["ego"] = e
        with torch.no_grad():
            a = policy.deterministic_action(model, {k: (v - stats["mean"][k]) / stats["std"][k] for k, v in st.items()}).numpy()
        j, s = rate(a)
        print(f"  {run}: accel {j:.2f} m/s^3, steer {s:.4f}")


if __name__ == "__main__":
    main(sys.argv[1:])
