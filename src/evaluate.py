"""Closed-loop evaluation: upstream run_evaluation with the fast featurizer.

Same metrics and JSON output as upstream `src.stage_4_evaluation.run_evaluation`; only the
per-step feature extraction is replaced by FastFeaturizer (~20x faster). By default the
inputs match what each policy was trained on; --upstream_features reproduces upstream
run_evaluation exactly, which differs from training in two ways:
  - bcs/cql get the SDC as an extra agent (see fast_features.py);
  - cql gets raw states, although stage 3.1 trains on states normalized with
    state_stats_structured.pt (the actor has no normalization of its own).

Run on CPU (CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu, as jobs/eval.sbatch does): with the
torch policy on GPU, rollouts are not reproducible (cuBLAS reduction order changes the
actions slightly and closed loop amplifies it); on CPU they are bit-identical and faster.

Usage:
  python evaluate.py --model_type bcs --checkpoint_path PATH --output_path OUT.json \
      [--scenario_list ../splits/test.txt | --scenario_dir DIR --num_scenarios N]
"""
import argparse, os, sys, tempfile

import jax
from jax import numpy as jnp
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "WaymoOfflineRL"))
from src.stage_4_evaluation import run_evaluation as ev
from src.stage_2_7_transformer_bc.networks import TransformerBCModel
from waymax import datatypes
from fast_features import FastFeaturizer
import policy

# Feature variant per model type: the Transformer BC (bct) was trained on stage 2.6 features.
FEATURE_VARIANT = "unified"
# CQL state normalization (mean, std dicts on the policy device); None = feed raw states.
STATE_STATS = None


def run_single_rollout(env, initial_state, model, model_type, config, map_data_dict):
    """Upstream run_single_rollout with FastFeaturizer in place of state_to_feature_dict."""
    current_state = env.reset(initial_state)
    featurize = FastFeaturizer(current_state, map_data_dict, config, variant=FEATURE_VARIANT)
    sdc_index = featurize.sdc
    jit_step = jax.jit(env.step)

    for _ in range(current_state.remaining_timesteps):
        feature_dict = featurize(current_state)
        state_dict_tensor = {k: torch.from_numpy(v).to(config.device).unsqueeze(0) for k, v in feature_dict.items()}
        if model_type == 'cql' and STATE_STATS is not None:
            mean, std = STATE_STATS
            state_dict_tensor = {k: (v - mean[k]) / std[k] for k, v in state_dict_tensor.items()}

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
    parser.add_argument('--model_type', type=str, required=True, choices=['bcs', 'bct', 'cql'],
                        help="bcs: MLP BC, bct: Transformer BC (stage 2.7), cql: CQL actor")
    parser.add_argument('--checkpoint_path', type=str, required=True)
    parser.add_argument('--scenario_dir', type=str,
                        default=os.path.expanduser('~/WaymoOfflineAgent/data/processed_validation'))
    parser.add_argument('--output_path', type=str, required=True)
    parser.add_argument('--num_scenarios', type=int, default=-1, help="-1 for all")
    parser.add_argument('--scenario_list', type=str, default=None,
                        help="File of scenario ids (e.g. ../splits/test.txt); restricts --scenario_dir to them")
    parser.add_argument('--upstream_features', action='store_true',
                        help="bcs/cql: reproduce upstream run_evaluation inputs exactly (see module doc)")
    parser.add_argument('--state_stats', type=str, default=ev.TrainingConfig().state_stats_structured_path,
                        help="cql: normalization stats the policy was trained with")
    parser.add_argument('--width', type=int, default=policy.BASE_WIDTH, help="cql: actor width (policy.py)")
    parser.add_argument('--depth', type=int, default=policy.BASE_DEPTH, help="cql: actor depth (policy.py)")
    args = parser.parse_args()
    # cql checkpoints (CQL and bca runs) hold a policy.py actor; upstream main() builds CQL_Actor(config)
    ev.CQL_Actor = lambda c: policy.sized_actor(c, args.width, args.depth)
    if args.upstream_features:
        assert args.model_type in ('bcs', 'cql'), "--upstream_features applies to bcs/cql"
        FEATURE_VARIANT = "unified_upstream"
    elif args.model_type == 'cql':
        stats = torch.load(args.state_stats, weights_only=True)
        device = ev.TrainingConfig().device
        STATE_STATS = ({k: v.to(device) for k, v in stats['mean'].items()},
                       {k: v.to(device) for k, v in stats['std'].items()})
        print(f"cql states normalized with {args.state_stats}")
    print(f"features: {'stage26' if args.model_type == 'bct' else FEATURE_VARIANT}")
    if args.scenario_list:
        # upstream main() globs a directory, so expose the listed scenarios as symlinks
        ids = open(args.scenario_list).read().split()
        linked = tempfile.mkdtemp(prefix="eval_scenarios_")
        for sid in ids:
            src = os.path.join(args.scenario_dir, sid + '.npz')
            assert os.path.exists(src), f"missing scenario {src}"
            os.symlink(src, os.path.join(linked, sid + '.npz'))
        args.scenario_dir = linked
        print(f"Evaluating {len(ids)} scenarios from {args.scenario_list}")
    print(f"policy device: {ev.TrainingConfig().device}, jax backend: {jax.default_backend()}")
    ev.run_single_rollout = run_single_rollout
    if args.model_type == 'bct':
        # Upstream main() only knows bcs/cql; a bct checkpoint is a plain state dict like bcs
        # and the model has the same call signature, so load it through the bcs path.
        ev.StructuredMLP_BC_Model = TransformerBCModel
        FEATURE_VARIANT = "stage26"
        args.model_type = 'bcs'
        ev.main(args)
        # record the real model type in the saved summary
        import json
        summary = json.load(open(args.output_path))
        summary['model_type'] = 'bct'
        json.dump(summary, open(args.output_path, 'w'), indent=4)
    else:
        ev.main(args)
