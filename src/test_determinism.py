"""Is a closed-loop rollout reproducible? Repeats one rollout and compares SDC trajectories.

Run with JAX_PLATFORMS=cpu or on a GPU to choose where Waymax steps; --policy_device picks
where the torch policy runs.

Usage: python test_determinism.py --scenario ID --policy_device {cpu,cuda} [--repeats 3]
"""
import argparse, os, sys, time
import numpy as np
import jax
from jax import numpy as jnp
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "WaymoOfflineRL"))
from src.shared.utils import TrainingConfig
from src.stage_4_evaluation import run_evaluation as ev
import render_offroad as ro


def main(args):
    config = TrainingConfig()
    config.device = args.policy_device
    model = ev.StructuredMLP_BC_Model(config)
    model.load_state_dict(torch.load(os.path.expanduser(args.checkpoint), map_location=config.device))
    model.to(config.device).eval()
    path = os.path.expanduser(f"~/WaymoOfflineAgent/data/processed_validation/{args.scenario}.npz")
    runs = []
    for _ in range(args.repeats):
        t0 = time.time()
        final = ro.rollout(path, model, config)
        sdc = int(jnp.argmax(final.object_metadata.is_sdc))
        runs.append(np.asarray(final.sim_trajectory.xy[sdc]))
        print(f"run: {time.time() - t0:.1f}s, end {runs[-1][-1].round(2).tolist()}", flush=True)
    for i in range(1, len(runs)):
        diff = np.abs(runs[i] - runs[0]).max(axis=-1)
        first = int(np.argmax(diff > 0)) if (diff > 0).any() else None
        print(f"run {i} vs run 0: max |dxy| {diff.max():.3e}, first differing step {first}")
    print(f"jax backend {jax.default_backend()}, policy on {args.policy_device}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", required=True)
    p.add_argument("--policy_device", default="cuda", choices=["cpu", "cuda"])
    p.add_argument("--checkpoint", default="~/WaymoOfflineAgent/models/bc_structured_policy_v2.pth")
    p.add_argument("--repeats", type=int, default=3)
    main(p.parse_args())
