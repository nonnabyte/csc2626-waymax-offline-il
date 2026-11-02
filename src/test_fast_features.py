"""Check FastFeaturizer against upstream state_to_feature_dict on closed-loop rollout states.

Rolls out the released MLP BC policy (so states drift off the log, as in evaluation) and at
every step compares both featurizers, then reports the max abs difference per feature group
and the time per step of each.

With --model_type bct, rolls out the Transformer BC and compares the stage26 variant against
upstream stage_2_7_transformer_bc.evaluate.state_to_feature_dict.

Usage: python test_fast_features.py --scenario_dir DIR --checkpoint PATH --num 20 [--model_type bct]
"""
import argparse, glob, os, sys, time
import numpy as np
import jax
from jax import numpy as jnp
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "WaymoOfflineRL"))
from src.shared.utils import construct_state_from_npz, TrainingConfig
from src.stage_4_evaluation import run_evaluation as ev
from waymax import config as _config, datatypes, dynamics, env as _env
from fast_features import FastFeaturizer


def main(args):
    config = TrainingConfig()
    if args.model_type == "bct":
        from src.stage_2_7_transformer_bc import evaluate as ev27
        from src.stage_2_7_transformer_bc.networks import TransformerBCModel
        model = TransformerBCModel(config)
        upstream = lambda state, map_data: ev27.state_to_feature_dict(state, config)
        variant = "stage26"
    else:
        model = ev.StructuredMLP_BC_Model(config)
        upstream = lambda state, map_data: ev.state_to_feature_dict(state, config, map_data)
        variant = "unified_upstream"
    model.load_state_dict(torch.load(args.checkpoint, map_location=config.device))
    model.to(config.device).eval()
    dyn = dynamics.InvertibleBicycleModel()
    max_diff, t_old, t_new, n_steps, n_reordered = {}, 0.0, 0.0, 0, 0
    for f in sorted(glob.glob(os.path.join(args.scenario_dir, "*.npz")))[: args.num]:
        data = np.load(f, allow_pickle=True)
        map_data = data["map_data"].item()
        state = construct_state_from_npz(data)
        env = _env.MultiAgentEnvironment(dynamics_model=dyn, config=_config.EnvironmentConfig(
            max_num_objects=state.num_objects, controlled_object=_config.ObjectType.SDC,
            metrics=_config.MetricsConfig(), rewards=_config.LinearCombinationRewardConfig(rewards={})))
        state = env.reset(state)
        step = jax.jit(env.step)
        fast = FastFeaturizer(state, map_data, config, variant=variant)
        sdc = fast.sdc
        for _ in range(int(state.remaining_timesteps)):
            a = time.perf_counter()
            old = upstream(state, map_data)
            b = time.perf_counter()
            new = fast(state)
            c = time.perf_counter()
            t_old += b - a; t_new += c - b; n_steps += 1
            for k in old:
                assert old[k].shape == new[k].shape and old[k].dtype == new[k].dtype, k
                max_diff[k] = max(max_diff.get(k, 0.0), float(np.max(np.abs(old[k] - new[k]))))
            # same agents, possibly in a different order (near-equal distances)?
            rows = lambda a: a[np.lexsort(a.T[::-1])]
            max_diff["agents as a set"] = max(max_diff.get("agents as a set", 0.0),
                                             float(np.max(np.abs(rows(old["agents"]) - rows(new["agents"])))))
            if not np.array_equal(old["agents"], new["agents"]):
                n_reordered += 1
                with torch.no_grad():
                    to_t = lambda d: {k: torch.from_numpy(v).to(config.device).unsqueeze(0) for k, v in d.items()}
                    act_gap = float((model(to_t(old)) - model(to_t(new))).abs().max())
                max_diff["action gap when reordered"] = max(max_diff.get("action gap when reordered", 0.0), act_gap)
            x = {k: torch.from_numpy(v).to(config.device).unsqueeze(0) for k, v in old.items()}
            with torch.no_grad():
                act = model(x).squeeze(0).cpu().numpy()
            state = step(state, datatypes.Action(
                data=jnp.zeros((state.num_objects, 2)).at[sdc].set(act),
                valid=jnp.zeros((state.num_objects, 1), dtype=bool).at[sdc].set(True)))
    print(f"\n=== {args.num} scenarios, {n_steps} steps, agent order differs at {n_reordered} steps ===")
    for k, v in max_diff.items():
        print(f"max |upstream - fast| {k:10s}: {v:.2e}")
    print(f"upstream {1000 * t_old / n_steps:.1f} ms/step | fast {1000 * t_new / n_steps:.2f} ms/step "
          f"| speedup {t_old / t_new:.0f}x")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scenario_dir", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--num", type=int, default=20)
    p.add_argument("--model_type", default="bcs", choices=["bcs", "bct"])
    main(p.parse_args())
