"""Where do the arms fail? Test success (mean over seeds) by scenario type, plus driving quality.

Scenario types come from the logged SDC over the simulated part (t = 10..90):
  turn       heading change > +30 deg (left) / < -30 deg (right), else straight
  start      speed at t=10 < 1 m/s (starts stationary)
  stop       moving (> 3 m/s) at some point and later < 0.5 m/s (logged stop)
  fast       max speed > 15 m/s
  dense      >= 10 other valid vehicles within 30 m at t=10
Categories are cached in OUT_DIR/test_scenario_types.json.
Per arm (eval tag, e.g. test or test_egomean): success per type, failure mode shares, and the
mean ade / progress / jerk / steer_rate where the eval JSON has them.

Usage: python breakdown.py TAG [TAG ...]   (e.g. test test_egomean test_idm)
"""
import json, os, sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "WaymoOfflineRL"))
D = "/w/20262/mnonna/outputs/eval"
SCEN = os.path.expanduser("~/WaymoOfflineAgent/data/processed_validation")
SPLIT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "splits", "test.txt")
CACHE = "/w/20262/mnonna/outputs/test_scenario_types.json"
ARMS = {"1 BC": "step2_bca_w256d4", "2 strong BC": "step3_sbc_drop10_w256d4",
        "3 hard negatives": "step3_hn1p10_m05_b001_w256d4", "4 BC + CQL": "step3_bccql3p10_a10_bw100_w256d4",
        "ctl steer x100": "step3_sbcsw100_drop10_w256d4"}


def scenario_types(ids):
    if os.path.exists(CACHE):
        return json.load(open(CACHE))
    from src.shared.utils import construct_state_from_npz
    out = {}
    for sid in ids:
        st = construct_state_from_npz(np.load(os.path.join(SCEN, sid + ".npz"), allow_pickle=True))
        log = st.log_trajectory
        sdc = int(np.argmax(np.asarray(st.object_metadata.is_sdc)))
        v = np.asarray(log.valid[sdc]); t = np.arange(10, 91); t = t[v[t]]
        yaw = np.unwrap(np.asarray(log.yaw[sdc, t]))
        sp = np.hypot(np.asarray(log.vel_x[sdc, t]), np.asarray(log.vel_y[sdc, t]))
        turn = np.degrees(yaw[-1] - yaw[0])
        moving = np.where(sp > 3)[0]
        xy = np.asarray(log.xy[:, 10]); ok = np.asarray(log.valid[:, 10]) & (np.asarray(st.object_metadata.object_types) == 1)
        ok[sdc] = False
        near = int((np.linalg.norm(xy[ok] - xy[sdc], axis=1) < 30).sum())
        out[sid] = {"turn": "left" if turn > 30 else "right" if turn < -30 else "straight",
                    "start": bool(sp[0] < 1.0), "stop": bool(len(moving) and (sp[moving[0]:] < 0.5).any()),
                    "fast": bool(sp.max() > 15), "dense": near >= 10}
    json.dump(out, open(CACHE, "w"))
    return out


def load(run, tag):
    p = os.path.join(D, f"{run}_{tag}.json")
    return {r["scenario_id"]: r for r in json.load(open(p))["per_scenario_results"]} if os.path.exists(p) else None


def main(tags):
    ids = [l.strip() for l in open(SPLIT) if l.strip()]
    T = scenario_types(ids)
    groups = {"all": ids, "left": [i for i in ids if T[i]["turn"] == "left"], "right": [i for i in ids if T[i]["turn"] == "right"],
              "straight": [i for i in ids if T[i]["turn"] == "straight"], "starts stopped": [i for i in ids if T[i]["start"]],
              "stops": [i for i in ids if T[i]["stop"]], "fast": [i for i in ids if T[i]["fast"]],
              "dense": [i for i in ids if T[i]["dense"]]}
    print("scenario types (n): " + ", ".join(f"{g} {len(v)}" for g, v in groups.items()))
    ok = lambda r: "error" not in r and r["goal_completed"] and not r["collided"] and not r["off_road"]
    for tag in tags:
        print(f"\n== {tag}: success % by type (mean over seeds found)")
        print(f"  {'arm':18s} {'seeds':5s} " + " ".join(f"{g[:9]:>9s}" for g in groups) + "   coll  off  nogoal   ade  progr  jerk  steer")
        for arm, base in ARMS.items():
            runs = [x for x in (load(f"{base}_s{s}", tag) for s in range(5)) if x is not None]
            if not runs:
                continue
            row = [100 * np.mean([np.mean([ok(r[i]) for i in g]) for r in runs]) for g in groups.values()]
            fail = [100 * np.mean([np.mean([r[i].get(k, False) for i in ids]) for r in runs]) for k in ("collided", "off_road")]
            nogoal = 100 * np.mean([np.mean([not r[i].get("goal_completed", False) for i in ids]) for r in runs])
            q = [np.mean([np.nanmean([r[i][k] if r[i].get(k) is not None else np.nan for i in ids]) for r in runs])
                 if k in runs[0][ids[0]] else np.nan for k in ("ade", "progress", "jerk", "steer_rate")]
            print(f"  {arm:18s} {len(runs):5d} " + " ".join(f"{x:9.1f}" for x in row)
                  + f"   {fail[0]:4.1f} {fail[1]:4.1f} {nogoal:6.1f}  {q[0]:5.2f} {q[1]:5.2f} {q[2]:5.2f} {q[3]:6.3f}")
        suffix = "_test_idm.json" if tag.endswith("idm") else "_test_log.json"  # expert / tracker runs
        for name in ("expert", "tracker"):
            for f in sorted(os.listdir(D)):
                if f.startswith(name) and f.endswith(suffix):
                    r = {x["scenario_id"]: x for x in json.load(open(os.path.join(D, f)))["per_scenario_results"]}
                    row = [100 * np.mean([ok(r[i]) for i in g]) for g in groups.values()]
                    q = [np.nanmean([r[i][k] if r[i].get(k) is not None else np.nan for i in ids]) if k in r[ids[0]] else np.nan
                         for k in ("ade", "progress", "jerk", "steer_rate")]
                    print(f"  {f[:-5][:18]:18s} {'':5s} " + " ".join(f"{x:9.1f}" for x in row) + " " * 21
                          + f"{q[0]:5.2f} {q[1]:5.2f} {q[2]:5.2f} {q[3]:6.3f}")


if __name__ == "__main__":
    main(sys.argv[1:])
