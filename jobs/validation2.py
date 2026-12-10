"""Second round of validation experiments (one per open uncertainty). Uses jobs/validation.py helpers.

Stages (python jobs/validation2.py STAGE [--submit]; existing runs / outputs are skipped):
  noroute   no-route runs completed to 5 seeds (arms 2, 3 first selection, 4) + arm 3 re-selected config
  nogoal    no route AND no goal features (--drop_goal): arms 2, 3, 4, 5 seeds
  norl      arm 4 without RL (--rl_weight 0: same trainer, lr, batches; actor trained by the BC term
            only), 5 seeds: test (ego-masked), test with IDM, and its no-route version
  seeds10   seeds 5-9 of the steering control and arm 2 (how often does a seed collapse?)
  last      model_last.pth instead of the best-val-loss checkpoint: arm 2 and control, 5 seeds, test
  robust    selection robustness: seeds 1, 2 of every arm 3 / arm 4 / control sweep config, on val
  idmcap    IDM vehicles that never get ahead of their logs: expert, tracker, all arms x 5 seeds, test
  lr        why is arm 4 without RL (98.2) better than the steering control (95.0)? Their BC losses weight
            steering ~alike; the trainers differ mainly in learning rate (3e-5 vs 1e-4). Swap it, 5 seeds, test:
            control / arm 2 / arm 3 at 3e-5, arm 4 without RL at 1e-4
  close     closing the stated limits: fresh held-out split (test2), two more network sizes, AWR (arm 5)
  spatial_epochs 2000-epoch run per method at its selected lr, seed 0, validation (select_epochs.py)
  spatial_tuned  5 seeds at the selected lr and training length (outputs/spatial_final_selection.json)
  transformer SceneTransformer policy for 6 methods, path-only route, seed 0, test and test2
  tf_lr       Transformer lr sweep (val, seed 0) for UNW/UNW_HN/AWR/CQL + seeds 1-2 for the two fix baselines
  tf_seeds    Transformer seeds 0-2 at the selected lr (outputs/tf_lr_selection.json), test and test2
  spatial_lr  learning-rate sweep (LR_GRID) per method, path-only route, seed 0, validation
  spatial   timing-free route input + no goal features: all arms, SPATIAL_SEEDS, test and test2
  hnnorm    hard negatives on the unweighted BC: 6 configs (margin x hinge weight) x 5 seeds, val + test
  bcloss2   that run under IDM / capped IDM and without the route; and arm 2 with the upstream loss minus
            its rarity weights (--bc_loss unweighted: physical units, so the upstream accel/steer balance)
  revision  report review, seed 0 on val, path-only route: (a) ego history + unweighted loss (the missing
            cell of the 2x2 of the two fixes) over the lr grid; (b) weights removed but physical units
            (--bc_loss unweighted) over the lr grid; (c) BC with ego history above lr 1e-3; (d-f) the add-ons
            own hyperparameters re-tuned in the final setting (hinge m x beta, AWR tau, CQL alpha / BC weight)
  bcloss    arm 2 trained with arm 4's BC term (--bc_loss normalized) in the BC trainer, 5 seeds, test
"""
import json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import validation as V
from validation import R, O, NOT_FLAGS, SPLIT, sbatch

A1, A2, A3, A3OLD, A4, CTL = ("step2_bca_w256d4", "step3_sbc_drop10_w256d4", "step3_hn1p10_m10_b001_w256d4",
                              "step3_hn1p10_m05_b001_w256d4", "step3_bccql3p10_a10_bw100_w256d4",
                              "step3_sbcsw100_drop10_w256d4")
EGO = ["--ego_history", "mean"]
SPLIT["test2"] = "../splits/test2.txt"
LR_GRID = (3e-5, 1e-4, 3e-4, 1e-3)
TF_LR_GRID = (3e-5, 1e-4, 3e-4)  # Transformer sweep (1e-3 omitted: unstable for attention without warmup)  # 1e-3 added: 4 of 7 methods peaked at 3e-4
SPATIAL_SEEDS = range(5)  # seed 0 pilot checked 2026-12-01; seeds 1-4 added
UNW, UNW_HN, NORL = "step4_sbc_drop10_w256d4_normloss", "step4_hn1p10_m10_nb10_w256d4_normloss", "step4_bccql3p10_a10_bw100_w256d4_norl"


def train(name, base, seed, extra=(), lr=None, algo=None, dep=None, epochs=None):
    """Train `name` from base's seed-0 run_args (+ extra flags) unless it exists; returns a job id or None."""
    if os.path.exists(os.path.join(R, name, "model_last.pth")):
        return None
    assert not os.path.exists(os.path.join(R, name)), f"{name}: incomplete run dir"
    a0 = json.load(open(os.path.join(R, f"{base}_s0", "run_args.json")))
    flags = []
    for k, v in a0.items():
        if k in NOT_FLAGS or v is None or v is False:
            continue
        flags += [f"--{k}"] if v is True else [f"--{k}", str(v)]
    return sbatch(["sbatch", "-J", name] + ([f"--dependency=afterok:{dep}"] if dep else []) + ["jobs/train.sbatch", algo or a0["algo"], str(seed), str(epochs or a0["epochs"]), str(lr or a0["lr"]),
                   name] + flags + list(extra))


def evaluate(run, split, tag, extra=(), dep=None, ckpt="model.pth", wd=("256", "4")):
    out = os.path.join(O, f"{run}_{split}_{tag}.json")
    if os.path.exists(out):
        return
    d = os.path.join(R, run)
    sbatch(["sbatch", "-J", f"ev_{run}_{split}_{tag}"] + ([f"--dependency=afterok:{dep}"] if dep else [])
           + ["jobs/eval.sbatch", "cql", os.path.join(d, ckpt), out, "--scenario_list", SPLIT[split], "--state_stats",
              os.path.join(d, "state_stats_structured.pt"), "--width", wd[0], "--depth", wd[1]] + list(extra))


def main(stage):
    short = lambda b: b.replace("step3_", "")
    if stage == "noroute":
        for base, seeds in ((A2, (3, 4)), (A3OLD, (3, 4)), (A4, (3, 4)), (A3, range(5))):
            for s in seeds:
                n = f"step4_{short(base)}_noroute_s{s}"
                evaluate(n, "test", "egomean", EGO + ["--route", "mean"], train(n, base, s, ["--drop_route"]))
    elif stage == "nogoal":
        for base in (A2, A3, A4):
            for s in range(5):
                n = f"step4_{short(base)}_nogoal_s{s}"
                evaluate(n, "test", "egomean", EGO + ["--route", "mean", "--goal", "mean"],
                         train(n, base, s, ["--drop_route", "--drop_goal"]))
    elif stage == "norl":
        for s in range(5):
            n = f"step4_{short(A4)}_norl_s{s}"
            j = train(n, A4, s, ["--rl_weight", "0"])
            evaluate(n, "test", "egomean", EGO, j)
            evaluate(n, "test", "idm", EGO + ["--sim_agents", "idm"], j)
            n = f"step4_{short(A4)}_norl_noroute_s{s}"
            evaluate(n, "test", "egomean", EGO + ["--route", "mean"], train(n, A4, s, ["--rl_weight", "0", "--drop_route"]))
    elif stage == "seeds10":
        for base in (CTL, A2):
            for s in range(5, 10):
                n = f"{base}_s{s}"
                evaluate(n, "test", "egomean", EGO, train(n, base, s))
    elif stage == "last":
        for base in (CTL, A2):
            for s in range(5):
                evaluate(f"{base}_s{s}", "test", "egomean_last", EGO, ckpt="model_last.pth")
    elif stage == "robust":
        for run0 in V.SWEEP_P10[1:]:  # arm 3, arm 4, control sweep configs
            for s in (1, 2):
                n = f"{run0[:-1]}{s}"
                evaluate(n, "val", "egomean", EGO, train(n, run0[:-3], s))
    elif stage == "idmcap":
        cap = ["--sim_agents", "idm_capped"]
        for name, mt, extra in (("expert", "expert", []), ("tracker_la0.5_g2.0", "tracker", ["--pp_lookahead", "0.5", "--pp_accel_gain", "2.0"])):
            V.evaluate(name, "test", "idmcap", extra + cap, model_type=mt)
        for base in (A1, A2, A3, A4, CTL):
            for s in range(5):
                evaluate(f"{base}_s{s}", "test", "idmcap", cap + ([] if base == A1 else EGO))
    elif stage == "lr":
        for base, lr, tag, extra in ((CTL, 3e-5, "lr3e5", []), (A2, 3e-5, "lr3e5", []), (A3, 3e-5, "lr3e5", []),
                                     (A4, 1e-4, "norl_lr1e4", ["--rl_weight", "0"])):
            for s in range(5):
                n = f"step4_{short(base)}_{tag}_s{s}"
                evaluate(n, "test", "egomean", EGO, train(n, base, s, extra, lr=lr))
    elif stage == "revision":
        # Cut to what fits the remaining time (single large-memory GPU node; a val evaluation takes ~2 h).
        # Order = packing order of jobs/pack_stage.py (3 trainings per job).
        DSP = "/w/20262/mnonna/ckpt/derived_spatial"
        sp = ["--route_input", "spatial", "--drop_goal", "--derived", DSP]
        rt = ["--route", "spatial", "--goal", "mean"]
        AWR = "step5_awr_t025_w256d4_normloss"
        tag = lambda lr: f"{lr:.0e}".replace("e-0", "e")
        num = lambda x: f"{x:g}".replace(".", "")
        cell = lambda lr, s: f"step10_sbc_drop00_w256d4_normloss_spatial_lr{tag(lr)}_s{s}"
        def cell_run(lr, s, splits):
            j = train(cell(lr, s), UNW, s, sp + ["--ego_dropout", "0"], lr=lr)
            for split in splits:
                evaluate(cell(lr, s), split, "spatial", rt, j)
        # (a) ego history + unweighted loss (sbc trainer, ego_dropout 0). First the 5 seeds at 3e-4, the lr of the
        # unweighted BC it is compared with (test, test2; no time to wait for a sweep), then the val lr check.
        cell_run(3e-5, 0, ["val"])
        cell_run(3e-4, 0, ["val", "test", "test2"])
        for s in range(1, 5):
            cell_run(3e-4, s, ["test", "test2"])
        # (c) BC with ego history above its selected lr (1e-3, the edge of the grid)
        base = lambda lr: evaluate(f"step7_bca_w256d4_spatial_lr{tag(lr)}_s0", "val", "spatial", rt,
                                   train(f"step7_bca_w256d4_spatial_lr{tag(lr)}_s0", A1, 0, sp, lr=lr))
        base(3e-3)
        cell_run(1e-4, 0, ["val"]); cell_run(1e-3, 0, ["val"]); base(1e-2)
        cell_run(3e-3, 0, ["val"])
        # (e) AWR temperature below and above the reported 0.25, at its selected lr
        for t in (0.1, 1.0):
            n = f"step10_awr_t{num(t)}_w256d4_normloss_spatial_lr1e4_s0"
            evaluate(n, "val", "spatial", EGO + rt, train(n, AWR, 0, sp + ["--advantages", DSP + "/value_w256d4", "--awr_tau", str(t)], lr=1e-4))
        # (f) CQL regularizer weight and BC weight around the reported (10, 100), at its selected lr
        for a, bw in ((1, 100), (30, 100), (10, 300)):
            n = f"step10_bccql3p10_a{a}_bw{bw}_w256d4_spatial_lr1e4_s0"
            evaluate(n, "val", "spatial", EGO + rt, train(n, A4, 0, sp + ["--cql_alpha", str(a), "--bc_weight", str(bw)], lr=1e-4))
    elif stage == "awrtau":
        # follow-up to `revision` (e): AWR at tau 0.1 scored above the unweighted BC on val with seed 0, so it gets
        # the same 5 seeds on test and test2 as every reported method.
        DSP = "/w/20262/mnonna/ckpt/derived_spatial"
        sp = ["--route_input", "spatial", "--drop_goal", "--derived", DSP]
        rt = ["--route", "spatial", "--goal", "mean"]
        for s in range(5):
            n = f"step10_awr_t01_w256d4_normloss_spatial_lr1e4_s{s}"
            j = train(n, "step5_awr_t025_w256d4_normloss", s, sp + ["--advantages", DSP + "/value_w256d4", "--awr_tau", "0.1"], lr=1e-4)
            for split in ("test", "test2"):
                evaluate(n, split, "spatial", EGO + rt, j)
    elif stage == "bcloss":
        for s in range(5):
            n = f"step4_{short(A2)}_normloss_s{s}"
            evaluate(n, "test", "egomean", EGO, train(n, A2, s, ["--bc_loss", "normalized"]))
    elif stage == "spatial":
        # timing-free route (spatial_route.py) and no goal features; seed 0 pilot first (SPATIAL_SEEDS).
        # Configs as selected before (no new sweep). Needs pack_spatial_route.py done for train and val.
        DSP = "/w/20262/mnonna/ckpt/derived_spatial"
        VDIR = DSP + "/value_w256d4"
        assert os.path.exists(DSP + "/state_stats_structured.pt"), "run pack_spatial_route.py --split train --stats_out first"
        sp = ["--route_input", "spatial", "--drop_goal", "--derived", DSP]
        vjob = None
        if not os.path.exists(VDIR + "/advantages.npy"):
            vjob = sbatch(["sbatch", "-J", "value_spatial", "jobs/value.sbatch", VDIR, "--derived", DSP,
                           "--route_input", "spatial", "--drop_goal"])
        AWR = "step5_awr_t025_w256d4_normloss"
        for base in (A1, A2, A3, A4, UNW, UNW_HN, AWR):
            for s in SPATIAL_SEEDS:
                n = f"step6_{re.sub(r'^step[0-9]_', '', base)}_spatial_s{s}"
                is_awr = base == AWR
                j = train(n, base, s, sp + (["--advantages", VDIR] if is_awr else []), dep=vjob if is_awr else None)
                for split in ("test", "test2"):
                    evaluate(n, split, "spatial", ([] if base == A1 else EGO) + ["--route", "spatial", "--goal", "mean"], j)
        for split in ("test", "test2"):
            V.evaluate("expert", split, "spatial", [], model_type="expert")
    elif stage == "spatial_epochs":
        # Training-length check: each method at its selected lr for 2000 epochs (vs 500), seed 0, validation.
        DSP = "/w/20262/mnonna/ckpt/derived_spatial"
        sel = json.load(open("/w/20262/mnonna/outputs/spatial_lr_selection.json"))
        sp = ["--route_input", "spatial", "--drop_goal", "--derived", DSP]
        AWR = "step5_awr_t025_w256d4_normloss"
        for base in (A1, A2, A3, A4, UNW, UNW_HN, AWR):
            short_ = re.sub(r'^step[0-9]_', '', base)
            s_ = sel[short_]
            n = f"{s_['prefix']}_e2000_s0"
            ev = ([] if base == A1 else EGO) + ["--route", "spatial", "--goal", "mean"]
            extra = sp + (["--advantages", DSP + "/value_w256d4"] if base == AWR else [])
            evaluate(n, "val", "spatial", ev, train(n, base, 0, extra, lr=s_["lr"], epochs=2000))
    elif stage == "spatial_tuned":
        # 5 seeds at each method's validation-selected learning rate and training length
        # (src/select_lr.py, src/select_epochs.py), test and test2. Methods whose selection is the
        # original (lr, 500 epochs) reuse their step6 runs (already 5 seeds, evaluated).
        DSP = "/w/20262/mnonna/ckpt/derived_spatial"
        sel = json.load(open("/w/20262/mnonna/outputs/spatial_final_selection.json"))
        sp = ["--route_input", "spatial", "--drop_goal", "--derived", DSP]
        AWR = "step5_awr_t025_w256d4_normloss"
        for base in (A1, A2, A3, A4, UNW, UNW_HN, AWR):
            short_ = re.sub(r'^step[0-9]_', '', base)
            s_ = sel[short_]
            if s_["prefix"].startswith("step6_"):
                continue
            ev = ([] if base == A1 else EGO) + ["--route", "spatial", "--goal", "mean"]
            extra = sp + (["--advantages", DSP + "/value_w256d4"] if base == AWR else [])
            for s in range(5):
                n = f"{s_['prefix']}_s{s}"
                j = train(n, base, s, extra, lr=s_["lr"], epochs=s_["epochs"])
                for split in ("test", "test2"):
                    evaluate(n, split, "spatial", ev, j)
    elif stage == "transformer":
        # TA feedback (policy class): the SceneTransformer backbone (policy.py) in place of the MLP, path-only
        # route, seed 0, each method at its current learning rate. Tests whether the conclusions depend on the
        # architecture: the two BC fixes (A1, A2, UNW) and the add-ons on the fixed BC (UNW_HN, AWR, A4).
        DSP = "/w/20262/mnonna/ckpt/derived_spatial"
        sp = ["--route_input", "spatial", "--drop_goal", "--derived", DSP, "--arch", "transformer"]
        AWR = "step5_awr_t025_w256d4_normloss"
        for base in (A1, A2, UNW, UNW_HN, AWR, A4):
            short_ = re.sub(r'^step[0-9]_', '', base)
            n = f"step8_{short_}_tf_spatial_s0"
            j = train(n, base, 0, sp + (["--advantages", DSP + "/value_w256d4"] if base == AWR else []))
            ev = ([] if base == A1 else EGO) + ["--route", "spatial", "--goal", "mean", "--arch", "transformer"]
            for split in ("test", "test2"):
                evaluate(n, split, "spatial", ev, j)
    elif stage == "tf_lr":
        # Transformer: per-method lr on val (seed 0) for the add-on comparisons (UNW, UNW_HN, AWR, A4):
        # the existing step8 run at its original lr plus the other values of TF_LR_GRID. The two fix
        # baselines (A1, A2) keep their original lr and get seeds 1-2 now (they do not depend on the sweep).
        DSP = "/w/20262/mnonna/ckpt/derived_spatial"
        sp = ["--route_input", "spatial", "--drop_goal", "--derived", DSP, "--arch", "transformer"]
        AWR = "step5_awr_t025_w256d4_normloss"
        for base in (UNW, UNW_HN, AWR, A4):
            short_ = re.sub(r'^step[0-9]_', '', base)
            ev = EGO + ["--route", "spatial", "--goal", "mean", "--arch", "transformer"]
            evaluate(f"step8_{short_}_tf_spatial_s0", "val", "spatial", ev)
            lr0 = json.load(open(os.path.join(R, f"{base}_s0", "run_args.json")))["lr"]
            for lr in TF_LR_GRID:
                if abs(lr - lr0) / lr0 < 1e-6:
                    continue
                n = f"step9_{short_}_tf_spatial_lr{lr:.0e}".replace("e-0", "e") + "_s0"
                extra = sp + (["--advantages", DSP + "/value_w256d4"] if base == AWR else [])
                evaluate(n, "val", "spatial", ev, train(n, base, 0, extra, lr=lr))
        for base in (A1, A2):
            short_ = re.sub(r'^step[0-9]_', '', base)
            ev = ([] if base == A1 else EGO) + ["--route", "spatial", "--goal", "mean", "--arch", "transformer"]
            for s in (1, 2):
                n = f"step8_{short_}_tf_spatial_s{s}"
                j = train(n, base, s, sp)
                for split in ("test", "test2"):
                    evaluate(n, split, "spatial", ev, j)
    elif stage == "tf_seeds":
        # Transformer: seeds 0-2 at each swept method's val-selected lr (outputs/tf_lr_selection.json),
        # test and test2. Seed 0 at the original lr is the existing step8 run.
        DSP = "/w/20262/mnonna/ckpt/derived_spatial"
        sp = ["--route_input", "spatial", "--drop_goal", "--derived", DSP, "--arch", "transformer"]
        AWR = "step5_awr_t025_w256d4_normloss"
        sel = json.load(open("/w/20262/mnonna/outputs/tf_lr_selection.json"))
        for base in (UNW, UNW_HN, AWR, A4):
            short_ = re.sub(r'^step[0-9]_', '', base)
            s_ = sel[short_]
            ev = EGO + ["--route", "spatial", "--goal", "mean", "--arch", "transformer"]
            extra = sp + (["--advantages", DSP + "/value_w256d4"] if base == AWR else [])
            for s in range(3):
                n = f"{s_['prefix']}_s{s}"
                j = train(n, base, s, extra, lr=s_["lr"])
                for split in ("test", "test2"):
                    evaluate(n, split, "spatial", ev, j)
    elif stage == "spatial_lr":
        # TA feedback: each method at its own best learning rate. Path-only route, seed 0, validation only:
        # the existing run at its original lr plus the two other values of LR_GRID; selection by val arrival.
        DSP = "/w/20262/mnonna/ckpt/derived_spatial"
        sp = ["--route_input", "spatial", "--drop_goal", "--derived", DSP]
        AWR = "step5_awr_t025_w256d4_normloss"
        for base in (A1, A2, A3, A4, UNW, UNW_HN, AWR):
            short_ = re.sub(r'^step[0-9]_', '', base)
            ev = ([] if base == A1 else EGO) + ["--route", "spatial", "--goal", "mean"]
            evaluate(f"step6_{short_}_spatial_s0", "val", "spatial", ev)
            lr0 = json.load(open(os.path.join(R, f"{base}_s0", "run_args.json")))["lr"]
            for lr in LR_GRID:
                if abs(lr - lr0) / lr0 < 1e-6:
                    continue
                n = f"step7_{short_}_spatial_lr{lr:.0e}".replace("e-0", "e") + "_s0"
                extra = sp + (["--advantages", DSP + "/value_w256d4"] if base == AWR else [])
                evaluate(n, "val", "spatial", ev, train(n, base, 0, extra, lr=lr))
    elif stage == "close":
        # (a) fresh held-out split test2 (make_splits.py): every reported method, 5 seeds, evaluation only
        V.evaluate("expert", "test2", "log", [], model_type="expert")
        V.evaluate("tracker_la0.5_g2.0", "test2", "log", ["--pp_lookahead", "0.5", "--pp_accel_gain", "2.0"], model_type="tracker")
        for base in (A1, A2, CTL, A3, A4, NORL, UNW, UNW_HN):
            for s in range(5):
                evaluate(f"{base}_s{s}", "test2", "egomean", [] if base == A1 else EGO)
        # (b) network size: weighted and unweighted BC at 256x2 and 512x4 (256x4 is the main size)
        for w, d in (("256", "2"), ("512", "4")):
            for tag, extra in (("", []), ("_normloss", ["--bc_loss", "normalized"])):
                for s in range(5):
                    n = f"step5_sbc_drop10_w{w}d{d}{tag}_s{s}"
                    j = train(n, A2, s, extra + ["--width", w, "--depth", d])
                    for split in ("test", "test2"):
                        evaluate(n, split, "egomean", EGO, j, wd=(w, d))
        # (c) arm 5, AWR on the unweighted BC: the planned 6-temperature sweep, all 5 seeds up front,
        #     config selected on val (seed 0) only
        for tau, tt in ((0.25, "025"), (0.5, "05"), (1, "1"), (2, "2"), (4, "4"), (8, "8")):
            for s in range(5):
                n = f"step5_awr_t{tt}_w256d4_normloss_s{s}"
                j = train(n, A2, s, ["--bc_loss", "normalized", "--awr_tau", str(tau), "--awr_max_weight", "20"], algo="awr")
                if s == 0:
                    evaluate(n, "val", "egomean", EGO, j)
                for split in ("test", "test2"):
                    evaluate(n, split, "egomean", EGO, j)
    elif stage == "hnnorm":
        # hard negatives on the unweighted BC. The unweighted training loss is ~150x the weighted one at
        # convergence (0.17 vs 0.001), so the hinge weights of the first sweep are scaled by 100. All 6 configs
        # get 5 seeds and test evals up front (one submission); the config is selected on val (seed 0) only.
        for m, mt in ((0.5, "05"), (1.0, "10")):
            for b, bt in ((0.1, "01"), (0.3, "03"), (1.0, "10")):
                for s in range(5):
                    n = f"step4_hn1p10_m{mt}_nb{bt}_w256d4_normloss_s{s}"
                    j = train(n, A3, s, ["--bc_loss", "normalized", "--hinge_margin", str(m), "--hinge_weight", str(b)])
                    if s == 0:
                        evaluate(n, "val", "egomean", EGO, j)
                    evaluate(n, "test", "egomean", EGO, j)
                    evaluate(n, "test", "idm", EGO + ["--sim_agents", "idm"], j)
                    evaluate(n, "test", "idmcap", EGO + ["--sim_agents", "idm_capped"], j)
    elif stage == "bcloss2":
        for s in range(5):
            n = f"step4_{short(A2)}_normloss_s{s}"
            evaluate(n, "test", "idm", EGO + ["--sim_agents", "idm"])
            evaluate(n, "test", "idmcap", EGO + ["--sim_agents", "idm_capped"])
            n = f"step4_{short(A2)}_normloss_noroute_s{s}"
            evaluate(n, "test", "egomean", EGO + ["--route", "mean"], train(n, A2, s, ["--bc_loss", "normalized", "--drop_route"]))
            n = f"step4_{short(A2)}_physloss_s{s}"
            evaluate(n, "test", "egomean", EGO, train(n, A2, s, ["--bc_loss", "unweighted"]))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    V.SUBMIT = "--submit" in sys.argv
    main(sys.argv[1] if len(sys.argv) > 1 else "")
