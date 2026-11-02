"""Recompute the training-time statistics from our preprocessed training data.

  action_weights_stage_2_6.pt  inverse-frequency action weights for the BC weighted MSE
                               (upstream stage_2_6_structured_bc/compute_action_weights.py,
                               from bc_structured_chunked_training)
  state_stats_structured.pt    per-feature mean/std CQL normalizes states with
                               (upstream stage_3_1_structured_mlp_cql/compute_state_stats_structured.py,
                               from cql_preprocessed)

Runs the upstream main()s with outputs redirected to --out and the worker count taken from
the Slurm allocation, so the released checkpoints' copies are never overwritten.

Usage: python compute_train_stats.py --out /w/20262/mnonna/ckpt/derived
"""
import argparse, importlib, multiprocessing, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "WaymoOfflineRL"))
from src.shared.utils import TrainingConfig

SCRIPTS = ["src.stage_2_6_structured_bc.compute_action_weights",
           "src.stage_3_1_structured_mlp_cql.compute_state_stats_structured"]


def main(args):
    os.makedirs(args.out, exist_ok=True)
    config = TrainingConfig()
    # action weights are written next to bcs_model_path, state stats to state_stats_structured_path
    config.bcs_model_path = os.path.join(args.out, "unused_bcs_model.pth")
    config.state_stats_structured_path = os.path.join(args.out, "state_stats_structured.pt")
    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
    multiprocessing.cpu_count = lambda: workers + 2  # upstream uses cpu_count() - 2 workers
    for name in SCRIPTS:
        module = importlib.import_module(name)
        module.TrainingConfig = lambda: config
        module.main()
    print("wrote:", sorted(os.listdir(args.out)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    main(p.parse_args())
