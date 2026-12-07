"""Pick each swept method's learning rate for the SceneTransformer policy on validation (path-only route,
seed 0): the step8 run at the configured lr plus step9_*_lr* runs over validation2.TF_LR_GRID. Same arrival
definition and tie rule (ties -> original lr) as select_lr.py. Writes outputs/tf_lr_selection.json.

Usage: python select_tf_lr.py
"""
import json, os
R, E = "/w/20262/mnonna/ckpt/runs", "/w/20262/mnonna/outputs/eval"


def arrival(path):  # same definition as select_lr.arrival (not imported: that module runs on import)
    r = json.load(open(path))["per_scenario_results"]
    ok = lambda x: "error" not in x and not x["collided"] and not x["off_road"]
    hit = sum(ok(x) and ((x["route_progress"] >= 0.9) if x.get("route_progress") is not None else x["goal_completed"]) for x in r)
    assert len(r) == 2000, path
    return 100.0 * hit / len(r)

OUT = "/w/20262/mnonna/outputs/tf_lr_selection.json"
BASES = ["step4_sbc_drop10_w256d4_normloss", "step4_hn1p10_m10_nb10_w256d4_normloss",
         "step5_awr_t025_w256d4_normloss", "step3_bccql3p10_a10_bw100_w256d4"]
GRID = (3e-5, 1e-4, 3e-4)

sel, missing = {}, []
for base in BASES:
    short = base.split("_", 1)[1]
    lr0 = json.load(open(os.path.join(R, f"{base}_s0", "run_args.json")))["lr"]
    val = {}
    for lr in GRID:
        orig = abs(lr - lr0) / lr0 < 1e-6
        prefix = f"step8_{short}_tf_spatial" if orig else f"step9_{short}_tf_spatial_lr{lr:.0e}".replace("e-0", "e")
        f = os.path.join(E, f"{prefix}_s0_val_spatial.json")
        if not os.path.exists(f):
            missing.append(f); continue
        val[lr] = (arrival(f), prefix)
    if len(val) == len(GRID):
        best = max(val, key=lambda k: (val[k][0], abs(k - lr0) / lr0 < 1e-6))
        sel[short] = {"lr": best, "prefix": val[best][1], "lr_original": lr0, "val": {f"{k:g}": round(v[0], 2) for k, v in val.items()}}
        print(f"{short:36s} " + "  ".join(f"{k:g}: {v[0]:5.1f}" for k, v in sorted(val.items())) + f"   -> {best:g} (was {lr0:g})")
if missing:
    raise SystemExit("missing val results:\n  " + "\n  ".join(missing))
json.dump(sel, open(OUT, "w"), indent=1)
print("wrote", OUT)
