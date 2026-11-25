"""Which input group causes the step-to-step action jitter of the BC policies?

On consecutive logged val steps (t, t+1), with inputs as at evaluation, the policy's action
change |a(s_t+1) - a(s_t)| is recomputed with one input group of s_t+1 held at its s_t value.
If holding a group fixed removes most of the change, that group's step-to-step variation
(e.g. the 15 closest agents / 50 closest lane points being re-selected and re-ordered) drives
the jitter. Reported: mean |delta accel| / 0.1 (m/s^3) and mean |delta steer| / 0.1, for the
full input and per held group; the expert's own action rate is the reference.
Usage: python check_jitter.py RUN [RUN ...]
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
    scen = np.sort(np.random.default_rng(0).choice(len(offsets) - 1, 300, replace=False))
    idx = np.concatenate([np.arange(offsets[i], offsets[i + 1]) for i in scen])
    ts = np.asarray(f["timestep"][idx])
    pair = np.where((np.diff(idx) == 1) & (np.diff(ts) == 1) & (np.isin(idx[:-1] + 1, offsets) == False))[0]
    keys = [k for k in meta["fields"] if k not in ("action", "reward", "timestep")]
    raw = {k: torch.from_numpy(np.asarray(f[k][idx])) for k in keys}
    act = np.asarray(f["action"][idx])
    rate = lambda d: (np.abs(d[:, 0]).mean() / 0.1, np.abs(d[:, 1]).mean() / 0.1)
    print(f"{len(pair)} consecutive pairs from 300 val scenarios; expert: accel {rate(act[pair + 1] - act[pair])[0]:.2f}, "
          f"steer {rate(act[pair + 1] - act[pair])[1]:.4f}")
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

        def act_of(s):
            with torch.no_grad():
                return policy.deterministic_action(model, {k: (v - stats["mean"][k]) / stats["std"][k] for k, v in s.items()}).numpy()
        a0 = act_of({k: v[pair] for k, v in st.items()})
        full = rate(act_of({k: v[pair + 1] for k, v in st.items()}) - a0)
        print(f"== {run}\n  all inputs change : accel {full[0]:5.2f}  steer {full[1]:.4f}")
        for g in keys:
            held = {k: (v[pair] if k == g else v[pair + 1]) for k, v in st.items()}
            r = rate(act_of(held) - a0)
            print(f"  {g:10s} held   : accel {r[0]:5.2f} ({100 * (1 - r[0] / full[0]):+4.0f}% removed)  "
                  f"steer {r[1]:.4f} ({100 * (1 - r[1] / full[1]):+4.0f}% removed)")
        only = {g: rate(act_of({k: (v[pair + 1] if k == g else v[pair]) for k, v in st.items()}) - a0) for g in keys}
        print("  only one group changes: " + ", ".join(f"{g} accel {r[0]:.2f} steer {r[1]:.4f}" for g, r in only.items()))


if __name__ == "__main__":
    main(sys.argv[1:])
