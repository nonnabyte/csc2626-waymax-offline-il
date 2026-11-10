"""Arm 3 diagnostic: what the hard-negative hinge does to trained policies.

For each run, on the mined negatives (states unaugmented, as at evaluation) and per family:
  active    hinge > 0 (|pi_k - a_neg_k| < m |delta_k|)
  far side  active with pi_k beyond a_neg_k, seen from a*_k: there the hinge gradient pushes pi_k
            further from the expert (the hinge is symmetric about a_neg_k)
  toward    mean of (pi_k - a*_k) * sign(delta_k) / |delta_k|: the policy's bias toward the
            failing direction, in units of the offset (0 = no bias, 1 = at the negative)
and on val (all samples, and speed >= 2 m/s) the mean signed error pi - a* and its median abs error.

Usage: python diag_hinge.py MARGIN RUN [RUN ...]   (256x4 runs under ckpt/runs)
"""
import json, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "WaymoOfflineRL"))
from src.shared.utils import TrainingConfig
import policy
import negatives

PACKED = os.path.expanduser("~/WaymoOfflineAgent/data/packed")
RUNS = "/w/20262/mnonna/ckpt/runs"
FAMILY = ["accel +", "steer -", "steer +"]  # negatives.families order


def memmap_fields(path):
    meta = json.load(open(os.path.join(path, "meta.json")))
    n = meta["n_samples"]
    return {k: np.memmap(os.path.join(path, f"{k}.bin"), m["dtype"], "r", shape=tuple([n] + m["shape"]))
            for k, m in meta["fields"].items() if k != "timestep"}


def predict_fn(run):
    config = TrainingConfig(); config.device = "cpu"
    d = os.path.join(RUNS, run)
    stats = torch.load(os.path.join(d, "state_stats_structured.pt"), weights_only=True)
    model = policy.sized_actor(config, 256, 4)
    model.load_state_dict(torch.load(os.path.join(d, "model.pth"), map_location="cpu")["actor_state_dict"])
    model.eval()

    def predict(fields, idx, keys):
        out = []
        with torch.no_grad():
            for s in range(0, len(idx), 8192):
                b = idx[s:s + 8192]
                st = {k: (torch.from_numpy(np.asarray(fields[k][b])) - stats["mean"][k]) / stats["std"][k] for k in keys}
                out.append(policy.deterministic_action(model, st).numpy())
        return np.concatenate(out)
    return predict


def main(margin, runs):
    train, val = memmap_fields(os.path.join(PACKED, "cql_train")), memmap_fields(os.path.join(PACKED, "cql_val"))
    keys = [k for k in train if k not in ("action", "reward")]
    rows, a_neg, dims, fam = negatives.load_negatives("/w/20262/mnonna/outputs/negatives", train["action"])
    order = np.argsort(rows, kind="stable")  # sorted reads from the memmap
    rows, a_neg, dims, fam = rows[order], a_neg[order], dims[order], fam[order]
    a_star = np.asarray(train["action"][rows])
    i = np.arange(len(rows))
    delta = a_neg[i, dims] - a_star[i, dims]
    val_idx = np.arange(len(val["action"]))
    val_a = np.asarray(val["action"])
    val_moving = np.asarray(val["ego"][:, 0]) >= 2.0
    print(f"margin {margin}; {len(rows)} negatives; |delta| per family: "
          + ", ".join(f"{FAMILY[f]} median {np.median(np.abs(delta[fam == f])):.3f}" for f in range(3)))
    for run in runs:
        predict = predict_fn(run)
        p = predict(train, rows, keys)[i, dims]
        hinge = np.maximum(0, margin - np.abs(p - a_neg[i, dims]) / np.abs(delta))
        active = hinge > 0
        far = active & ((p - a_neg[i, dims]) * np.sign(delta) > 0)
        toward = (p - a_star[i, dims]) * np.sign(delta) / np.abs(delta)
        print(f"== {run}")
        for f in range(3):
            m = fam == f
            print(f"  {FAMILY[f]:8s} n {m.sum():6d}  active {active[m].mean():6.1%}  far side {far[m].mean():6.1%} "
                  f"(of active {far[m].sum() / max(active[m].sum(), 1):6.1%})  toward mean {toward[m].mean():+.3f} "
                  f"median {np.median(toward[m]):+.3f}  hinge mean {hinge[m].mean():.4f}")
        pv = predict(val, val_idx, keys)
        e = pv - val_a
        for name, m in (("all", slice(None)), ("speed >= 2", val_moving)):
            print(f"  val {name}: mean signed error accel {e[m, 0].mean():+.4f} steer {e[m, 1].mean():+.5f}; "
                  f"median |error| accel {np.median(np.abs(e[m, 0])):.4f} steer {np.median(np.abs(e[m, 1])):.5f}")


if __name__ == "__main__":
    main(float(sys.argv[1]), sys.argv[2:])
