"""Time the pieces of one upstream closed-loop rollout: env setup, jit, featurize, policy, step.

Usage: python profile_eval.py --scenario_dir DIR --checkpoint PATH --num 3
"""
import argparse, glob, os, sys, time
from collections import defaultdict
import numpy as np
import jax
from jax import numpy as jnp
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "WaymoOfflineRL"))
from src.shared.utils import construct_state_from_npz, TrainingConfig
from src.stage_4_evaluation import run_evaluation as ev
from waymax import config as _config, datatypes, dynamics, env as _env


def main(args):
    config = TrainingConfig()
    model = ev.StructuredMLP_BC_Model(config)
    model.load_state_dict(torch.load(args.checkpoint, map_location=config.device))
    model.to(config.device).eval()
    dyn = dynamics.InvertibleBicycleModel()
    for f in sorted(glob.glob(os.path.join(args.scenario_dir, "*.npz")))[: args.num]:
        t = defaultdict(float)
        t0 = time.perf_counter()
        data = np.load(f, allow_pickle=True)
        map_data = data["map_data"].item()
        state = construct_state_from_npz(data)
        env = _env.MultiAgentEnvironment(dynamics_model=dyn, config=_config.EnvironmentConfig(
            max_num_objects=state.num_objects, controlled_object=_config.ObjectType.SDC,
            metrics=_config.MetricsConfig(), rewards=_config.LinearCombinationRewardConfig(rewards={})))
        state = env.reset(state)
        t["load+reset"] = time.perf_counter() - t0
        step = jax.jit(env.step)
        sdc = int(jnp.argmax(state.object_metadata.is_sdc))
        for i in range(int(state.remaining_timesteps)):
            a = time.perf_counter()
            feats = ev.state_to_feature_dict(state, config, map_data)
            b = time.perf_counter()
            x = {k: torch.from_numpy(v).to(config.device).unsqueeze(0) for k, v in feats.items()}
            with torch.no_grad():
                act = model(x).squeeze(0).cpu().numpy()
            c = time.perf_counter()
            action = datatypes.Action(
                data=jnp.zeros((state.num_objects, 2)).at[sdc].set(act),
                valid=jnp.zeros((state.num_objects, 1), dtype=bool).at[sdc].set(True))
            state = step(state, action)
            jax.block_until_ready(state.sim_trajectory.x)
            d = time.perf_counter()
            t["featurize"] += b - a
            t["policy"] += c - b
            t["step (first, incl. compile)" if i == 0 else "step"] += d - c
        print(os.path.basename(f), f"objects={state.num_objects}",
              " | ".join(f"{k} {v:.2f}s" for k, v in t.items()), f"| total {sum(t.values()):.1f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scenario_dir", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--num", type=int, default=3)
    main(p.parse_args())
