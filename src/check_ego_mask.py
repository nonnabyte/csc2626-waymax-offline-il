"""Ego-dropout train/eval mismatch check.

Policies trained with --ego_dropout 1.0 never see ego accel / yaw_rate (always the training
mean, 0 after normalization), so the first-layer weights on those two inputs keep their
initial values. Evaluation feeds the real values. For each run this prints
  - |W| of the first Linear layer on the ego accel / yaw_rate columns vs the other columns,
    and the cosine of those columns between the trained and a freshly initialised layer
    is not available, so we print whether they moved from init via the AdamW-only drift
  - on val samples: action difference between real history and history set to the mean.
Usage: python check_ego_mask.py RUN [RUN ...]
"""
import json, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "WaymoOfflineRL"))
from src.shared.utils import TrainingConfig
import policy

PACKED = os.path.expanduser("~/WaymoOfflineAgent/data/packed/cql_val")
RUNS = "/w/20262/mnonna/ckpt/runs"


def memmap_fields(path):
    meta = json.load(open(os.path.join(path, "meta.json")))
    n = meta["n_samples"]
    return {k: np.memmap(os.path.join(path, f"{k}.bin"), m["dtype"], "r", shape=tuple([n] + m["shape"]))
            for k, m in meta["fields"].items() if k != "timestep"}


def main(runs):
    val = memmap_fields(PACKED)
    keys = [k for k in val if k not in ("action", "reward")]
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(val["action"]), 50000, replace=False))
    raw = {k: torch.from_numpy(np.asarray(val[k][idx])) for k in keys}
    speed = raw["ego"][:, 0].numpy()
    for run in runs:
        config = TrainingConfig(); config.device = "cpu"
        d = os.path.join(RUNS, run)
        stats = torch.load(os.path.join(d, "state_stats_structured.pt"), weights_only=True)
        model = policy.sized_actor(config, 256, 4)
        model.load_state_dict(torch.load(os.path.join(d, "model.pth"), map_location="cpu")["actor_state_dict"])
        model.eval()
        norm = lambda st: {k: (v - stats["mean"][k]) / stats["std"][k] for k, v in st.items()}
        masked = dict(raw); e = raw["ego"].clone(); e[:, 1:] = stats["mean"]["ego"][1:]; masked["ego"] = e
        with torch.no_grad():
            a_real = policy.deterministic_action(model, norm(raw)).numpy()
            a_mask = policy.deterministic_action(model, norm(masked)).numpy()
        # first Linear layer: which columns are ego accel / yaw rate (state keys concatenated in backbone order)
        W = model.backbone.mlp_body[0].weight.detach()
        n_ego = 3
        print(f"== {run}")
        print(f"  first-layer |W| mean: ego speed col {W[:, 0].abs().mean():.4f}, accel col {W[:, 1].abs().mean():.4f}, "
              f"yaw col {W[:, 2].abs().mean():.4f}, all other cols {W[:, n_ego:].abs().mean():.4f}  (init bound {1 / np.sqrt(W.shape[1]):.4f})")
        zn = norm(raw)["ego"][:, 1:].numpy()
        print(f"  normalized real accel/yaw at val: |mean| {np.abs(zn).mean(0).round(3).tolist()}, p99 {np.quantile(np.abs(zn), .99, axis=0).round(2).tolist()}")
        for name, m in (("all", slice(None)), ("speed >= 2", speed >= 2)):
            d_ = np.abs(a_real[m] - a_mask[m])
            e_real = np.abs(a_real[m] - np.asarray(val["action"][idx])[m]); e_mask = np.abs(a_mask[m] - np.asarray(val["action"][idx])[m])
            print(f"  {name}: |a_real - a_masked| median accel {np.median(d_[:, 0]):.4f} steer {np.median(d_[:, 1]):.5f}, "
                  f"p99 accel {np.quantile(d_[:, 0], .99):.3f} steer {np.quantile(d_[:, 1], .99):.4f}; "
                  f"median |err| vs expert real accel {np.median(e_real[:, 0]):.4f} steer {np.median(e_real[:, 1]):.5f} | "
                  f"masked accel {np.median(e_mask[:, 0]):.4f} steer {np.median(e_mask[:, 1]):.5f}")


if __name__ == "__main__":
    main(sys.argv[1:])
