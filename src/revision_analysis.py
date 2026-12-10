"""Report-revision diagnostics from existing runs (path-only route, MLP, selected learning rates).

A. Arrival and outcomes split by moving / near-stationary logged ego (route_progress None = logged path < 1 m),
   and how far the "did not arrive" rollouts got. 5 seeds, test.
B. Hard-negative hinge on the trained policies: share of mined negatives with an active one-sided hinge (m = 1),
   for the unweighted BC (never trained with the hinge) and for BC + hard negatives. States as at evaluation
   (path-only route, goal features and ego acceleration / yaw rate at their training mean).
C. AWR weights at tau = 0.25: share at the clip, effective sample size, advantage statistics.

Usage: python revision_analysis.py
"""
import json, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "WaymoOfflineRL"))
E, R = "/w/20262/mnonna/outputs/eval", "/w/20262/mnonna/ckpt/runs"
SEL = json.load(open("/w/20262/mnonna/outputs/spatial_final_selection.json"))
NAMES = [("BC with ego history", "bca_w256d4"), ("BC, weighted", "sbc_drop10_w256d4"), ("+ hard neg. (weighted)", "hn1p10_m10_b001_w256d4"),
         ("BC, unweighted", "sbc_drop10_w256d4_normloss"), ("+ hard neg.", "hn1p10_m10_nb10_w256d4_normloss"),
         ("+ AWR", "awr_t025_w256d4_normloss"), ("+ CQL", "bccql3p10_a10_bw100_w256d4")]

print("== A. moving vs near-stationary scenarios (test, mean over 5 seeds, %)")
print(f"{'method':24s} {'arr all':>8s} {'arr mov':>8s} {'arr stat':>8s} | moving: {'coll':>6s} {'offrd':>6s} {'short':>6s} | short: median progress, share < 0.5 | stationary: coll offrd notgoal")
for name, short in NAMES:
    rows = []
    for s in range(5):
        r = json.load(open(f"{E}/{SEL[short]['prefix']}_s{s}_test_spatial.json"))["per_scenario_results"]
        assert len(r) == 1000 and not any("error" in x for x in r)
        st = np.array([x.get("route_progress") is None for x in r])
        col = np.array([x["collided"] for x in r]); off = np.array([x["off_road"] for x in r]) & ~col
        prog = np.array([x["route_progress"] if x.get("route_progress") is not None else np.nan for x in r])
        goal = np.array([x["goal_completed"] for x in r])
        arr = ~col & ~off & np.where(st, goal, np.nan_to_num(prog) >= 0.9)
        short_ = ~st & ~col & ~off & ~arr
        rows.append([100 * arr.mean(), 100 * arr[~st].mean(), 100 * arr[st].mean(), 100 * col[~st].mean(), 100 * off[~st].mean(),
                     100 * short_[~st].mean(), np.median(prog[short_]), 100 * (prog[short_] < 0.5).mean(),
                     100 * col[st].mean(), 100 * off[st].mean(), 100 * (st & ~col & ~off & ~arr)[st].mean(), st.sum()])
    m = np.mean(rows, 0)
    print(f"{name:24s} {m[0]:8.1f} {m[1]:8.1f} {m[2]:8.1f} | {m[3]:14.1f} {m[4]:6.1f} {m[5]:6.1f} | {m[6]:6.2f} {m[7]:6.1f} | {m[8]:6.1f} {m[9]:6.1f} {m[10]:6.1f}  (n stationary {int(m[11])})")

print("\n== C. AWR weights (tau 0.25, clip 20)")
adv = np.load("/w/20262/mnonna/ckpt/derived_spatial/value_w256d4/advantages.npy").astype(np.float64)
for tau in (0.1, 0.25, 0.5, 1.0, 2.0):
    w = np.minimum(np.exp(adv / (tau * adv.std())), 20.0)
    print(f"tau {tau:4}: at clip {100 * (w >= 20).mean():5.2f}%  weight < 0.1: {100 * (w < 0.1).mean():5.2f}%  effective sample size {100 * w.sum() ** 2 / (len(w) * (w ** 2).sum()):5.1f}% "
          f" share of total weight held by clipped samples {100 * w[w >= 20].sum() / w.sum():5.1f}%")

print("\n== B. hinge activity on the mined negatives (one-sided, m = 1)")
from src.shared.utils import TrainingConfig
import policy, negatives
PACKED = os.path.expanduser("~/WaymoOfflineAgent/data/packed/cql_train")
meta = json.load(open(os.path.join(PACKED, "meta.json"))); n = meta["n_samples"]
F = {k: np.memmap(os.path.join(PACKED, f"{k}.bin"), m["dtype"], "r", shape=tuple([n] + m["shape"])) for k, m in meta["fields"].items() if k != "timestep"}
route = np.memmap(os.path.join(PACKED, "route_spatial.bin"), np.float32, "r", shape=(n, 10, 2))
keys = [k for k in F if k not in ("action", "reward")]
rows, a_neg, dims, fam = negatives.load_negatives("/w/20262/mnonna/outputs/negatives", F["action"])
o = np.argsort(rows, kind="stable"); rows, a_neg, dims, fam = rows[o], a_neg[o], dims[o], fam[o]
a_star = np.asarray(F["action"][rows]); i = np.arange(len(rows))
delta = a_neg[i, dims] - a_star[i, dims]
print(f"{len(rows)} negatives")
for name, short in (NAMES[3], NAMES[4]):
    res = []
    for s in range(5):
        d = f"{R}/{SEL[short]['prefix']}_s{s}"
        stats = torch.load(d + "/state_stats_structured.pt", weights_only=True)
        config = TrainingConfig(); config.device = "cpu"
        model = policy.sized_actor(config, 256, 4); model.load_state_dict(torch.load(d + "/model.pth", map_location="cpu")["actor_state_dict"]); model.eval()
        out = []
        with torch.no_grad():
            for b0 in range(0, len(rows), 8192):
                b = rows[b0:b0 + 8192]
                st = {k: torch.from_numpy(np.asarray(route[b] if k == "route" else F[k][b])).float() for k in keys}
                st["ego"][:, 1:] = stats["mean"]["ego"][1:]; st["rules"][:, :3] = stats["mean"]["rules"][:3]
                st = {k: (v - stats["mean"][k]) / stats["std"][k] for k, v in st.items()}
                out.append(policy.deterministic_action(model, st).numpy())
        p = np.concatenate(out)[i, dims]
        margin = (a_neg[i, dims] - p) * np.sign(delta) / np.abs(delta)   # 1 at the expert action, 0 at the failing action
        hinge = np.maximum(0, 1.0 - margin)
        res.append([100 * (hinge > 0).mean(), hinge.mean(), np.median(margin), 100 * (margin < 0.5).mean(), 100 * (margin < 0).mean()]
                   + [100 * (hinge[fam == f] > 0).mean() for f in range(3)])
    m, sd = np.mean(res, 0), np.std(res, 0, ddof=1)
    print(f"{name:16s} hinge active {m[0]:5.1f} +- {sd[0]:.1f}%  mean hinge {m[1]:.4f}  median margin {m[2]:.3f}  closer to the failing action than halfway {m[3]:.1f}%  "
          f"beyond the failing action {m[4]:.2f}%  active by family (accel+, steer-, steer+): {m[5]:.1f} {m[6]:.1f} {m[7]:.1f}")
