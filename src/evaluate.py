"""Closed-loop evaluation: upstream run_evaluation with the fast featurizer.

Same CLI, metrics and JSON output as upstream `src.stage_4_evaluation.run_evaluation`; only
the per-step feature extraction is replaced by FastFeaturizer (~20x faster, same features).

Usage:
  python evaluate.py --model_type bcs --checkpoint_path PATH --output_path OUT.json \
      [--scenario_dir DIR] [--num_scenarios N]
"""
import argparse, os, sys

import jax
from jax import numpy as jnp
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "WaymoOfflineRL"))
from src.stage_4_evaluation import run_evaluation as ev
from waymax import datatypes
from fast_features import FastFeaturizer


def run_single_rollout(env, initial_state, model, model_type, config, map_data_dict):
    """Upstream run_single_rollout with FastFeaturizer in place of state_to_feature_dict."""
    current_state = env.reset(initial_state)
    featurize = FastFeaturizer(current_state, map_data_dict, config)
    sdc_index = featurize.sdc
    jit_step = jax.jit(env.step)

    for _ in range(current_state.remaining_timesteps):
        feature_dict = featurize(current_state)
        state_dict_tensor = {k: torch.from_numpy(v).to(config.device).unsqueeze(0) for k, v in feature_dict.items()}

        with torch.no_grad():
            if model_type == 'bcs':
                action_tensor = model(state_dict_tensor)
            elif model_type == 'cql':
                mean, _ = model(state_dict_tensor)
                action_tensor = torch.tanh(mean) * model.action_scale + model.action_bias
            else:
                raise ValueError(f"Unknown model_type: {model_type}")
            action_kinematic = action_tensor.squeeze(0).cpu().numpy()

        all_agent_actions = jnp.zeros((current_state.num_objects, 2))
        final_action_data = all_agent_actions.at[sdc_index].set(action_kinematic)
        action_valid_mask = jnp.zeros((current_state.num_objects, 1), dtype=bool).at[sdc_index].set(True)
        current_state = jit_step(current_state, datatypes.Action(data=final_action_data, valid=action_valid_mask))

    return current_state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Closed-loop evaluation (fast featurizer).")
    parser.add_argument('--model_type', type=str, required=True, choices=['bcs', 'cql'])
    parser.add_argument('--checkpoint_path', type=str, required=True)
    parser.add_argument('--scenario_dir', type=str,
                        default=os.path.expanduser('~/WaymoOfflineAgent/data/processed_validation'))
    parser.add_argument('--output_path', type=str, required=True)
    parser.add_argument('--num_scenarios', type=int, default=-1, help="-1 for all")
    ev.run_single_rollout = run_single_rollout
    ev.main(parser.parse_args())
