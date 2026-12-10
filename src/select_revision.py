"""Selection for the revision stage (validation2.py revision): val arrival, seed 0, path-only route.

Per group, every grid point with its val arrival and the best one. Writes outputs/revision_selection.json:
{group: {"prefix": best run name without _sN, "val": arrival, "current": the reported config and its val,
         "grid": {prefix: val}}}. Refuses to write while a val result is missing (pass --partial to print anyway).
"""
import glob, json, os, re, sys

E = "/w/20262/mnonna/outputs/eval"
OUT = "/w/20262/mnonna/outputs/revision_selection.json"


def arrival(prefix):
    f = f"{E}/{prefix}_s0_val_spatial.json"
    if not os.path.exists(f):
        return None
    r = json.load(open(f))["per_scenario_results"]
    assert len(r) == 2000, f
    ok = lambda x: "error" not in x and not x["collided"] and not x["off_road"]
    return 100.0 * sum(ok(x) and ((x["route_progress"] >= 0.9) if x.get("route_progress") is not None else x["goal_completed"]) for x in r) / len(r)


tag = lambda lr: f"{lr:.0e}".replace("e-0", "e")
num = lambda x: f"{x:g}".replace(".", "")
GROUPS = {
    "ego_history_unweighted": ([f"step10_sbc_drop00_w256d4_normloss_spatial_lr{tag(lr)}" for lr in (3e-5, 1e-4, 3e-4, 1e-3, 3e-3)], None),
    "physical_unweighted": ([f"step10_sbc_drop10_w256d4_physloss_spatial_lr{tag(lr)}" for lr in (3e-5, 1e-4, 3e-4, 1e-3)], None),
    "ego_history_weighted": (["step7_bca_w256d4_spatial_lr3e3", "step7_bca_w256d4_spatial_lr1e2"], "step7_bca_w256d4_spatial_lr1e3"),
    "hard_negatives": ([f"step10_hn1p10_m{num(m)}_nb{num(b)}_w256d4_normloss_spatial_lr3e4" for m in (0.5, 1.0, 2.0) for b in (0.3, 1.0, 3.0, 10.0)
                        if (m, b) != (1.0, 1.0)], "step7_hn1p10_m10_nb10_w256d4_normloss_spatial_lr3e4"),
    "awr": ([f"step10_awr_t{num(t)}_w256d4_normloss_spatial_lr1e4" for t in (0.1, 0.5, 1.0, 2.0)], "step6_awr_t025_w256d4_normloss_spatial"),
    "cql": ([f"step10_bccql3p10_a{a}_bw{bw}_w256d4_spatial_lr1e4" for a, bw in ((1, 100), (3, 100), (30, 100), (10, 30), (10, 300))],
            "step7_bccql3p10_a10_bw100_w256d4_spatial_lr1e4"),
}
print(f"reference: BC, unweighted (selected lr) val {arrival('step7_sbc_drop10_w256d4_normloss_spatial_lr3e4'):.2f}")
sel, missing = {}, 0
for g, (grid, cur) in GROUPS.items():
    vals = {p: arrival(p) for p in grid + ([cur] if cur else [])}
    print(f"== {g}")
    for p, v in vals.items():
        print(f"  {p:66s} {'missing' if v is None else f'{v:5.2f}'}{'   (reported)' if p == cur else ''}")
    missing += sum(v is None for v in vals.values())
    done = {p: v for p, v in vals.items() if v is not None}
    if done:
        best = max(done, key=lambda p: (done[p], p == cur))  # ties -> the reported config
        sel[g] = {"prefix": best, "val": round(done[best], 2), "current": cur, "current_val": None if cur is None else round(vals[cur], 2),
                  "grid": {p: round(v, 2) for p, v in done.items()}}
        print(f"  -> {best} ({done[best]:.2f})")
if missing and "--partial" not in sys.argv:
    raise SystemExit(f"{missing} val results missing")
if not missing:
    json.dump(sel, open(OUT, "w"), indent=1); print("wrote", OUT)
