"""Train one upstream policy from scratch, seeded, into its own run directory.

  --algo bcs  MLP BC        (stage_2_8_structured_mlp_bc.train, data: cql_preprocessed)
  --algo bct  Transformer BC (stage_2_7_transformer_bc.train,   data: bc_structured_chunked)
  --algo cql  CQL           (stage_3_1_structured_mlp_cql.train, data: cql_preprocessed)

Upstream trainers save to (and resume from, if present) the released checkpoint paths and
are not seeded. Here every run gets a fresh RUN_DIR: the model, TensorBoard logs, the action
weights / state stats it used (from compute_train_stats.py), and run_args.json with the
arguments and git commit. Validation uses the *_validation dirs, i.e. splits/val.txt only.

Usage: python train.py --algo bcs --seed 0 --run_dir DIR --epochs 500 --lr 1e-4
"""
import argparse, importlib, json, os, random, shutil, subprocess, sys

import numpy as np
import torch

SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SRC, "..", "third_party", "WaymoOfflineRL"))
from src.shared.utils import TrainingConfig

ALGOS = {
    "bcs": "src.stage_2_8_structured_mlp_bc.train",
    "bct": "src.stage_2_7_transformer_bc.train",
    "cql": "src.stage_3_1_structured_mlp_cql.train",
}


def main(args):
    os.makedirs(args.run_dir, exist_ok=False)
    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)

    config = TrainingConfig()
    config.learning_rate, config.num_epochs = args.lr, args.epochs
    config.batch_size, config.num_workers = args.batch_size, args.num_workers
    # BC trainers save the best model here and would resume from it if it existed;
    # they read action_weights_stage_2_6.pt from the same directory.
    model_path = os.path.join(args.run_dir, "model.pth")
    config.bcs_model_path = config.bcs_model_path_v2 = config.bcs_t_model_path = model_path
    shutil.copy(os.path.join(args.derived, "action_weights_stage_2_6.pt"), args.run_dir)
    config.state_stats_structured_path = os.path.join(args.run_dir, "state_stats_structured.pt")
    shutil.copy(os.path.join(args.derived, "state_stats_structured.pt"), config.state_stats_structured_path)
    if args.train_dir:  # e.g. a directory of symlinks to a subset of scenarios
        config.cql_preprocess_dir = config.bcs_preprocess_train_dir = args.train_dir

    commit = subprocess.run(["git", "-C", SRC, "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    with open(os.path.join(args.run_dir, "run_args.json"), "w") as f:
        json.dump({**vars(args), "commit": commit, "config": str(config)}, f, indent=2)

    os.chdir(args.run_dir)  # upstream writes TensorBoard logs (and CQL checkpoints) to ./runs/
    importlib.import_module(ALGOS[args.algo]).train(config)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--algo", required=True, choices=sorted(ALGOS))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--run_dir", required=True)
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--batch_size", type=int, default=1024)
    p.add_argument("--num_workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)) - 1)
    p.add_argument("--derived", default="/w/20262/mnonna/ckpt/derived",
                   help="dir with action_weights_stage_2_6.pt and state_stats_structured.pt")
    p.add_argument("--train_dir", default=None, help="override the training .pt directory")
    main(p.parse_args())
