"""Pick each method's learning rate on validation (path-only route, seed 0), TA feedback.

For every method, the val arrival rate (spatial_results.py definition) of the seed-0 run at each
learning rate of validation2.LR_GRID: the original run (step6_*) at its configured lr, the others
step7_*_lr*. Ties go to the original lr. Writes OUT (default outputs/spatial_lr_selection.json):
{short_name: {"lr": best, "prefix": run name without _sN, "val": {lr: arrival}}}.
Refuses to write while any grid point lacks its val result.

Usage: python select_lr.py [OUT]
"""
import json, os, sys

R, E = "/w/20262/mnonna/ckpt/runs", "/w/20262/mnonna/outputs/eval"
OUT = sys.argv[1] if len(sys.argv) > 1 else "/w/20262/mnonna/outputs/spatial_lr_selection.json"
BASES = ["step2_bca_w256d4", "step3_sbc_drop10_w256d4", "step3_hn1p10_m10_b001_w256d4", "step3_bccql3p10_a10_bw100_w256d4",
         "step4_sbc_drop10_w256d4_normloss", "step4_hn1p10_m10_nb10_w256d4_normloss", "step5_awr_t025_w256d4_normloss"]
GRID = (3e-5, 1e-4, 3e-4, 1e-3)


def arrival(path):
    r = json.load(open(path))["per_scenario_results"]
    ok = lambda x: "error" not in x and not x["collided"] and not x["off_road"]
    hit = sum(ok(x) and ((x["route_progress"] >= 0.9) if x.get("route_progress") is not None else x["goal_completed"]) for x in r)
    assert len(r) == 2000, path
    return 100.0 * hit / len(r)


sel, missing = {}, []
for base in BASES:
    short = base.split("_", 1)[1]
    lr0 = json.load(open(os.path.join(R, f"{base}_s0", "run_args.json")))["lr"]
    val = {}
    for lr in GRID:
        prefix = f"step6_{short}_spatial" if abs(lr - lr0) / lr0 < 1e-6 else f"step7_{short}_spatial_lr{lr:.0e}".replace("e-0", "e")
        f = os.path.join(E, f"{prefix}_s0_val_spatial.json")
        if not os.path.exists(f):
            missing.append(f); continue
        val[lr] = (arrival(f), prefix)
    if len(val) == len(GRID):
        best = max(val, key=lambda k: (val[k][0], abs(k - lr0) / lr0 < 1e-6))  # ties -> original lr
        sel[short] = {"lr": best, "prefix": val[best][1], "lr_original": lr0, "val": {f"{k:g}": round(v[0], 2) for k, v in val.items()}}
        print(f"{short:36s} " + "  ".join(f"{k:g}: {v[0]:5.1f}" for k, v in sorted(val.items())) + f"   -> {best:g} (was {lr0:g})")
if missing:
    raise SystemExit("missing val results:\n  " + "\n  ".join(missing))
json.dump(sel, open(OUT, "w"), indent=1)
print("wrote", OUT)
