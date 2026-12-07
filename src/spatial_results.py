"""Path-only route results (validation2.py spatial): 5 seeds per method, test and test2.

Metrics per rollout (no evaluation errors expected; an error counts as a failure):
  arrival  no collision, no off-road, and route_progress >= 0.9 (progress along the logged path,
           EasyChauffeur-style); when the logged path is under 1 m (near-stationary human,
           route_progress None) the old goal criterion (within 3 m of the logged end) is used.
  success  the original criterion: goal reached (within 3 m of the logged end), no collision, no off-road.
Comparisons: Welch t-test over seed means; a seed x scenario bootstrap (10000 draws, paired over
scenarios) as in final_results.py; and an exact McNemar test on per-scenario outcomes, where each
method's outcome on a scenario is its majority over the 5 seeds (>= 3 of 5), so every scenario is
one paired observation. Holm correction over the comparison family for both Welch and McNemar.

Usage: python spatial_results.py [EVAL_DIR] [tuned|transformer]
  tuned: each method at its validation-selected learning rate and training length
  (outputs/spatial_final_selection.json; select_lr.py, select_epochs.py).
  transformer: the SceneTransformer policy, 3 seeds; the four add-on comparisons at their
  validation-selected lr (outputs/tf_lr_selection.json, select_tf_lr.py), the two fix baselines at
  their configured lr; hard negatives on the weighted BC not run. McNemar majority is >= 2 of 3.
"""
import json, os, sys

import numpy as np
from scipy import stats

D = sys.argv[1] if len(sys.argv) > 1 else "/w/20262/mnonna/outputs/eval"
TUNED = len(sys.argv) > 2 and sys.argv[2] == "tuned"
TF = len(sys.argv) > 2 and sys.argv[2] == "transformer"
NS = 3 if TF else 5
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ARMS = {
    "BC with ego history": "step6_bca_w256d4_spatial",
    "BC (weighted loss)": "step6_sbc_drop10_w256d4_spatial",
    "+ hard negatives (weighted)": "step6_hn1p10_m10_b001_w256d4_spatial",
    "BC (unweighted loss)": "step6_sbc_drop10_w256d4_normloss_spatial",
    "+ hard negatives (unweighted)": "step6_hn1p10_m10_nb10_w256d4_normloss_spatial",
    "+ AWR (unweighted)": "step6_awr_t025_w256d4_normloss_spatial",
    "BC + CQL": "step6_bccql3p10_a10_bw100_w256d4_spatial",
}
COMPARE = [("BC (weighted loss)", "BC with ego history"), ("BC (unweighted loss)", "BC (weighted loss)"),
           ("+ hard negatives (weighted)", "BC (weighted loss)"), ("+ hard negatives (unweighted)", "BC (unweighted loss)"),
           ("+ AWR (unweighted)", "BC (unweighted loss)"), ("BC + CQL", "BC (unweighted loss)")]


def outcome(r, metric):
    if "error" in r or r["collided"] or r["off_road"]:
        return False
    if metric == "success" or r.get("route_progress") is None:
        return bool(r["goal_completed"])
    return r["route_progress"] >= 0.9


def load(path, ids, metric):
    rows = {r["scenario_id"]: r for r in json.load(open(path))["per_scenario_results"]}
    assert set(rows) == set(ids), path
    return np.array([outcome(rows[i], metric) for i in ids], float), rows


def holm(ps):
    """Holm-Bonferroni adjusted p-values, same order as ps."""
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def mcnemar(a, b):
    """Exact two-sided McNemar on paired binary outcomes: (A-only wins, B-only wins, p)."""
    n10, n01 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    p = stats.binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    return n10, n01, p


def main():
    rng = np.random.default_rng(0)
    if TF:
        sel = json.load(open("/w/20262/mnonna/outputs/tf_lr_selection.json"))
        del ARMS["+ hard negatives (weighted)"]
        COMPARE[:] = [c for c in COMPARE if c[0] in ARMS]
        for arm, base in list(ARMS.items()):
            short = base[len("step6_"):-len("_spatial")]
            ARMS[arm] = sel[short]["prefix"] if short in sel else f"step8_{short}_tf_spatial"
            lr = f"lr {sel[short]['lr']:g} (configured {sel[short]['lr_original']:g})" if short in sel else "configured lr"
            print(f"{arm:32s} {lr} -> {ARMS[arm]}")
    if TUNED:
        sel = json.load(open("/w/20262/mnonna/outputs/spatial_final_selection.json"))
        for arm, base in list(ARMS.items()):
            s = sel[base[len("step6_"):-len("_spatial")]]
            ARMS[arm] = s["prefix"]
            print(f"{arm:32s} lr {s['lr']:g} (configured {s['lr_original']:g}), {s['epochs']} epochs -> {s['prefix']}")
    for split in ("test", "test2"):
        ids = open(os.path.join(ROOT, "splits", f"{split}.txt")).read().split()
        for metric in ("arrival", "success"):
            print(f"\n=== {split}, {metric} (%) ===")
            ex, _ = load(os.path.join(D, f"expert_{split}_spatial.json"), ids, metric)
            print(f"{'expert':32s} {100 * ex.mean():5.1f}")
            M = {}
            for arm, base in ARMS.items():
                runs = [load(os.path.join(D, f"{base}_s{s}_{split}_spatial.json"), ids, metric) for s in range(NS)]
                S = np.stack([r[0] for r in runs]); M[arm] = S
                v = 100 * S.mean(1)
                h = stats.t.ppf(0.975, NS - 1) * v.std(ddof=1) / np.sqrt(NS)
                extra = ""
                if metric == "arrival":
                    col = np.mean([np.mean([rr["collided"] for rr in r[1].values()]) for r in runs]) * 100
                    off = np.mean([np.mean([rr["off_road"] for rr in r[1].values()]) for r in runs]) * 100
                    jerk = np.mean([np.mean([rr["jerk"] for rr in r[1].values() if rr.get("jerk") is not None]) for r in runs])
                    extra = f"  collided {col:4.1f}  off-road {off:4.1f}  jerk {jerk:5.2f}"
                print(f"{arm:32s} seeds " + " ".join(f"{x:5.1f}" for x in v) + f"  mean {v.mean():5.1f} sd {v.std(ddof=1):4.2f} (±{h:.1f}){extra}")
            W = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=10000).T / len(ids)
            print("comparison (A - B)                                          diff   welch p (Holm)     bootstrap 95% CI   McNemar A-only/B-only  p (Holm)")
            rows = []
            for a, b in COMPARE:
                sa, sb = 100 * M[a].mean(1), 100 * M[b].mean(1)
                p = stats.ttest_ind(sa, sb, equal_var=False).pvalue
                boot = []
                for S in (M[a], M[b]):
                    per = 100 * S @ W
                    pick = rng.integers(len(S), size=(10000, len(S)))
                    boot.append(per[pick, np.arange(10000)[:, None]].mean(1))
                lo, hi = np.percentile(boot[0] - boot[1], [2.5, 97.5])
                n10, n01, pm = mcnemar((M[a].sum(0) > NS / 2).astype(int), (M[b].sum(0) > NS / 2).astype(int))
                rows.append((a, b, sa.mean() - sb.mean(), p, lo, hi, n10, n01, pm))
            hw, hm = holm(np.array([r[3] for r in rows])), holm(np.array([r[8] for r in rows]))
            for (a, b, d, p, lo, hi, n10, n01, pm), pw, pmh in zip(rows, hw, hm):
                print(f"  {a:30s} - {b:24s} {d:+5.1f}   {p:7.4f} ({pw:6.4f})   [{lo:+5.1f}, {hi:+5.1f}]   {n10:4d}/{n01:<4d}  {pm:8.2e} ({pmh:8.2e})")


if __name__ == "__main__":
    main()
