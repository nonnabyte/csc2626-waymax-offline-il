"""Run the upstream training-data preprocessors on our splits.

  --stage bcs: stage_2_6 structured chunks -> bc_structured_chunked_{training,validation}
               (Transformer BC, stage 2.7)
  --stage cql: stage_3_offline_rl structured transitions -> cql_preprocessed{,_validation}
               (MLP BC stage 2.8 and CQL stage 3.1; the README's stage_3_1 preprocess is
               not in the repo, this is the script that writes the format they read)

Wraps the upstream per-scenario functions so that the worker count follows the Slurm
allocation, finished scenarios are skipped on rerun (upstream main() deletes its output
first), and the validation split is restricted to splits/val.txt so checkpoint selection
never sees the test scenarios.

Usage: python preprocess.py --stage {bcs,cql} [--splits train val] [--workers N]
"""
import argparse, glob, importlib, multiprocessing, os, sys, time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "third_party", "WaymoOfflineRL"))
from src.shared.utils import TrainingConfig

STAGES = {
    "bcs": ("src.stage_2_6_structured_bc.preprocess", "bcs_preprocess_train_dir", "bcs_preprocess_val_dir"),
    "cql": ("src.stage_3_offline_rl.preprocess", "cql_preprocess_dir", "cql_preprocess_val_dir"),
}


def main(args):
    module, train_attr, val_attr = STAGES[args.stage]
    process = importlib.import_module(module).process_single_scenario_file
    config = TrainingConfig()
    for split in args.splits:
        in_dir = config.train_data_dir if split == "train" else config.val_data_dir
        out_dir = getattr(config, train_attr if split == "train" else val_attr)
        os.makedirs(out_dir, exist_ok=True)
        files = sorted(glob.glob(os.path.join(in_dir, "*.npz")))
        if split == "val":
            keep = set(open(os.path.join(ROOT, "splits", "val.txt")).read().split())
            files = [f for f in files if os.path.basename(f)[:-4] in keep]
            assert len(files) == len(keep), f"{len(keep) - len(files)} val scenarios missing from {in_dir}"
        todo = [f for f in files
                if not os.path.exists(os.path.join(out_dir, os.path.basename(f)[:-4] + ".pt"))]
        print(f"[{args.stage}/{split}] {len(files)} scenarios, {len(files) - len(todo)} already done, "
              f"{len(todo)} to process -> {out_dir} ({args.workers} workers)", flush=True)
        t0 = time.time()
        with multiprocessing.Pool(args.workers) as pool:
            for i, _ in enumerate(pool.imap_unordered(process, [(f, config, out_dir) for f in todo],
                                                      chunksize=16), 1):
                if i % 5000 == 0 or i == len(todo):
                    print(f"[{args.stage}/{split}] {i}/{len(todo)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        n_out = len(glob.glob(os.path.join(out_dir, "*.pt")))
        print(f"[{args.stage}/{split}] done: {n_out} .pt files for {len(files)} scenarios "
              f"(upstream skips scenarios with no valid samples)", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=sorted(STAGES))
    p.add_argument("--splits", nargs="+", default=["val", "train"])
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    main(p.parse_args())
