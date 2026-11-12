"""Validation experiments on the final configs (evaluate.py options, see its docstring).

Stages (python jobs/validation.py STAGE [--submit]; prints the sbatch commands otherwise):
  egomask   ego-dropout-1.0 runs re-evaluated with ego history fed as the training mean, as they
            were trained: final configs x 5 seeds on test, and every p=1.0 sweep config on val
            (re-checks the selection).
  tracker   no-learning baseline: pure pursuit on the route input, 6 configs on val (the arms'
            sweep budget); `tracker_test LA G` evaluates the chosen one on test.
  idm       reactive other vehicles (IDM): final configs x 5 seeds and the expert, on test.
  seeds RUN0  a config re-selected under the corrected evaluation: seeds 1-4 trained from RUN0's
            run_args (seed-0 run, name ending _s0), all 5 evaluated on test with --ego_history mean.
  noroute   no oracle route: arms 2-4 retrained with --drop_route (seed-0 recipe, seeds 0-2),
            evaluated on test with --route mean.
Existing outputs are skipped.
"""
import json, os, subprocess, sys

R, O = "/w/20262/mnonna/ckpt/runs", "/w/20262/mnonna/outputs/eval"
FINAL = {"arm1": "step2_bca_w256d4", "arm2": "step3_sbc_drop10_w256d4", "arm3": "step3_hn1p10_m05_b001_w256d4",
         "arm4": "step3_bccql3p10_a10_bw100_w256d4", "ctl": "step3_sbcsw100_drop10_w256d4"}
SWEEP_P10 = ["step3_sbc_drop10_w256d4_s0"] + [f"step3_hn1p10_m{m}_b{b}_w256d4_s0" for m in ("05", "10")
                                             for b in ("0001", "0003", "001")] \
    + [f"step3_bccql3p10_a{a}_bw{w}_w256d4_s0" for a in (1, 5, 10) for w in (10, 100)] \
    + [f"step3_sbcsw{k}_drop10_w256d4_s0" for k in (10, 100, 1000)]
SPLIT = {"val": "../splits/val.txt", "test": "../splits/test.txt"}
NOT_FLAGS = {"algo", "seed", "run_dir", "epochs", "lr", "commit", "config"}
SUBMIT = "--submit" in sys.argv


def sbatch(cmd):
    print(" ".join(cmd))
    if not SUBMIT:
        return "DRY"
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.split()[-1]


def ego_p10(run):
    return json.load(open(os.path.join(R, run, "run_args.json"))).get("ego_dropout", 0.0) == 1.0


def evaluate(run, split, tag, extra=(), dep=None, model_type="cql"):
    out = os.path.join(O, f"{run}_{split}_{tag}.json")
    if os.path.exists(out):
        print(f"# exists: {out}")
        return
    d = os.path.join(R, run)
    ckpt = ["none"] if model_type in ("expert", "tracker") else [os.path.join(d, "model.pth"), "--state_stats",
                                                            os.path.join(d, "state_stats_structured.pt"),
                                                            "--width", "256", "--depth", "4"]
    cmd = ["sbatch", "-J", f"ev_{run}_{split}_{tag}"] + ([f"--dependency=afterok:{dep}"] if dep else [])
    cmd += ["jobs/eval.sbatch", model_type] + ckpt[:1] + [out, "--scenario_list", SPLIT[split]] + ckpt[1:] + list(extra)
    sbatch(cmd)


def main(stage):
    if stage == "egomask":
        for base in list(FINAL.values())[1:]:
            for s in range(5):
                evaluate(f"{base}_s{s}", "test", "egomean", ["--ego_history", "mean"])
        for run in SWEEP_P10:
            assert ego_p10(run), run
            evaluate(run, "val", "egomean", ["--ego_history", "mean"])
    elif stage == "tracker":
        for la in (0.5, 1.0, 1.5):
            for g in (1.0, 2.0):
                evaluate(f"tracker_la{la}_g{g}", "val", "log", ["--pp_lookahead", str(la), "--pp_accel_gain", str(g)],
                         model_type="tracker")
    elif stage == "tracker_test":
        la, g = sys.argv[2], sys.argv[3]
        for agents_ in ("log", "idm"):
            evaluate(f"tracker_la{la}_g{g}", "test", agents_, ["--pp_lookahead", la, "--pp_accel_gain", g,
                                                               "--sim_agents", agents_], model_type="tracker")
    elif stage == "idm":
        evaluate("expert", "test", "idm", ["--sim_agents", "idm"], model_type="expert")
        evaluate("expert", "test", "log", [], model_type="expert")
        for base in FINAL.values():
            for s in range(5):
                run = f"{base}_s{s}"
                ego = ["--ego_history", "mean"] if ego_p10(run) else []
                evaluate(run, "test", "idm", ["--sim_agents", "idm"] + ego)
    elif stage == "seeds":
        run0 = sys.argv[2]
        assert run0.endswith("_s0") and ego_p10(run0), run0
        a0 = json.load(open(os.path.join(R, run0, "run_args.json")))
        for s in range(5):
            n, dep = f"{run0[:-1]}{s}", None
            if not os.path.exists(os.path.join(R, n, "model_last.pth")):
                assert not os.path.exists(os.path.join(R, n)), f"{n}: incomplete run dir"
                flags = [x for k, v in a0.items() if k not in NOT_FLAGS and v is not None for x in (f"--{k}", str(v))]
                dep = sbatch(["sbatch", "-J", n, "jobs/train.sbatch", a0["algo"], str(s), str(a0["epochs"]),
                              str(a0["lr"]), n] + flags)
            evaluate(n, "test", "egomean", ["--ego_history", "mean"], dep=dep)
    elif stage == "noroute":
        for arm in ("arm2", "arm3", "arm4"):
            a0 = json.load(open(os.path.join(R, f"{FINAL[arm]}_s0", "run_args.json")))
            for s in range(3):
                n = f"step4_{FINAL[arm]}_noroute_s{s}".replace("step3_", "")
                dep = None
                if not os.path.exists(os.path.join(R, n, "model_last.pth")):
                    assert not os.path.exists(os.path.join(R, n)), f"{n}: incomplete run dir"
                    flags = [x for k, v in a0.items() if k not in NOT_FLAGS and v is not None for x in (f"--{k}", str(v))]
                    dep = sbatch(["sbatch", "-J", n, "jobs/train.sbatch", a0["algo"], str(s), str(a0["epochs"]),
                                  str(a0["lr"]), n] + flags + ["--drop_route"])
                evaluate(n, "test", "egomean", ["--ego_history", "mean", "--route", "mean"], dep=dep)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
