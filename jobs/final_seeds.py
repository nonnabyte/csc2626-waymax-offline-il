"""Final phase: each selected config x seeds 0-4, closed-loop on the 1000 test scenarios.

Each recipe is rebuilt from its seed-0 run_args.json with only --seed / --run_dir changed, so the
seeded runs cannot drift from the selected config. An existing seed run is reused only if its
run_args match the seed-0 ones (keys missing in older runs must equal today's train_fast default).
Prints the sbatch commands; run with --submit to submit them.
Usage (from the repo root): python jobs/final_seeds.py [--submit]
"""
import json, os, subprocess, sys

R, O = "/w/20262/mnonna/ckpt/runs", "/w/20262/mnonna/outputs/eval"
SELECTED = {  # arm -> seed-0 run (select_configs.py on val)
    "arm1": "step2_bca_w256d4_s0",
    "arm2": "step3_sbc_drop10_w256d4_s0",
    "arm3": "step3_hn1p10_m05_b001_w256d4_s0",
    "arm4": "step3_bccql3p10_a10_bw100_w256d4_s0",
    "ctl_sw100": "step3_sbcsw100_drop10_w256d4_s0",
}
SEEDS = range(5)
NOT_FLAGS = {"algo", "seed", "run_dir", "epochs", "lr", "commit", "config"}  # positional in train.sbatch, or metadata
IGNORE = {"seed", "run_dir", "commit", "config"}  # may differ between seeds of one recipe
DEFAULTS = {"ego_dropout": 0.0, "steer_weight": 1.0, "perturb_prob": 0.0, "perturb_lat": 1.0, "perturb_yaw": 0.1,
            "negatives": "/w/20262/mnonna/outputs/negatives", "hinge_margin": 1.0, "hinge_weight": 0.1,
            "hinge_side": "two", "neg_batch": 256, "max_control_dev": 1.0,
            "advantages": "/w/20262/mnonna/ckpt/derived/value_w256d4", "awr_tau": 1.0, "awr_max_weight": 20.0,
            "cql_alpha": 10.0, "bc_mode": "td3bc", "bc_weight": 1.0, "bc_q_weight": 2.5, "batch_size": 1024,
            "derived": "/w/20262/mnonna/ckpt/derived", "train_data": None, "val_data": None}


def recipe(args):
    return {k: v for k, v in {**DEFAULTS, **args}.items() if k not in IGNORE}


def sbatch(cmd, submit):
    print(" ".join(cmd))
    if not submit:
        return "DRY"
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.split()[-1]


def main(submit):
    for arm, run0 in SELECTED.items():
        a0 = json.load(open(os.path.join(R, run0, "run_args.json")))
        assert a0["seed"] == 0 and run0.endswith("_s0")
        for s in SEEDS:
            n = f"{run0[:-1]}{s}"
            d = os.path.join(R, n)
            dep = []
            if os.path.exists(os.path.join(d, "model_last.pth")):
                a = json.load(open(os.path.join(d, "run_args.json")))
                assert a["seed"] == s and recipe(a) == recipe(a0), f"{n}: args differ from {run0}"
                print(f"# {arm} {n}: trained (commit {a['commit']})")
            else:
                assert not os.path.exists(d), f"{n}: incomplete run dir, inspect it"
                flags = []
                for k, v in a0.items():
                    if k not in NOT_FLAGS and v is not None:
                        flags += [f"--{k}", str(v)]
                j = sbatch(["sbatch", "-J", n, "jobs/train.sbatch", a0["algo"], str(s), str(a0["epochs"]),
                            str(a0["lr"]), n] + flags, submit)
                dep = [f"--dependency=afterok:{j}"]
            out = os.path.join(O, f"{n}_test.json")
            if os.path.exists(out):
                print(f"# {arm} {n}: test eval exists")
                continue
            sbatch(["sbatch", "-J", f"ev_{n}_test"] + dep + ["jobs/eval.sbatch", "cql", os.path.join(d, "model.pth"),
                    out, "--scenario_list", "../splits/test.txt", "--state_stats",
                    os.path.join(d, "state_stats_structured.pt"), "--width", str(a0["width"]),
                    "--depth", str(a0["depth"])], submit)


if __name__ == "__main__":
    main("--submit" in sys.argv)
