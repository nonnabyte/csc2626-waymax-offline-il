"""Check FastFeaturizer against the preprocessed training samples (ground truth).

Along the logged trajectory, the closed-loop features must equal what the policy was trained
on: the unified variant vs cql_preprocessed (MLP BC, CQL), stage26 vs bc_structured_chunked
(Transformer BC). Uses val-split scenarios, which were preprocessed into both formats.

Usage: python test_features_vs_training.py --num 50
"""
import argparse, os, sys
import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "third_party", "WaymoOfflineRL"))
from src.shared.utils import construct_state_from_npz, TrainingConfig
from fast_features import FastFeaturizer

VARIANTS = {"unified": "cql_preprocess_val_dir", "stage26": "bcs_preprocess_val_dir"}


def main(args):
    config = TrainingConfig()
    ids = open(os.path.join(ROOT, "splits", "val.txt")).read().split()[: args.num]
    for variant, attr in VARIANTS.items():
        max_diff, n = {}, 0
        for sid in ids:
            pt = os.path.join(getattr(config, attr), sid + ".pt")
            if not os.path.exists(pt):
                continue
            samples = torch.load(pt, weights_only=False)
            data = np.load(os.path.join(config.val_data_dir, sid + ".npz"), allow_pickle=True)
            state = construct_state_from_npz(data)  # sim_trajectory == log_trajectory
            fast = FastFeaturizer(state, data["map_data"].item(), config, variant=variant)
            for s in samples:
                new = fast(state.replace(timestep=s["timestep"]))
                for k, v in s["state"].items():
                    max_diff[k] = max(max_diff.get(k, 0.0), float(np.max(np.abs(np.asarray(v, np.float32) - new[k]))))
                n += 1
        print(f"\n=== {variant} vs {attr}: {n} training samples ===")
        for k, v in max_diff.items():
            print(f"max |training - fast| {k:10s}: {v:.2e}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--num", type=int, default=50)
    main(p.parse_args())
