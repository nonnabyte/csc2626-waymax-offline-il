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
--model_type expert replays the logged SDC through the same bicycle model and metrics
(ceiling for the action space); --checkpoint_path is then ignored.

Validation options (defaults reproduce the evaluation above exactly):
  --ego_history mean   cql: set ego accel / yaw_rate to their training mean before normalization,
                       as --ego_dropout 1.0 training always did (otherwise the real values enter
                       through first-layer weights that never received a gradient).
  --route mean         cql: route input fed as its training mean (runs trained with --drop_route).
  --goal mean          cql: goal features rules[0:3] fed as their training mean (--drop_goal runs).
  --sim_agents idm_capped  as idm, but a vehicle never gets ahead of its logged motion: whenever its
                       IDM position would be in front of its next logged position (along the logged
                       heading) it takes the logged state. Vehicles can still slow down for the SDC,
                       but keep the stops (lights, queues) their logs made.
  --sim_agents idm     other moving vehicles are driven by Waymax's IDMRoutePolicy along their
                       logged paths (reactive to the SDC) instead of replaying the log; desired
                       speed = each vehicle's max logged speed. Static objects (max logged speed
                       < 1 m/s), pedestrians and cyclists, and objects not valid now or at the
                       next logged step follow the log, so objects still appear/leave as logged.
  --model_type tracker no learning: pure pursuit on the same 'route' input (logged SDC positions
                       0.5..5 s ahead) with lookahead --pp_lookahead s x speed (3..25 m) and
                       speed control accel = --pp_accel_gain x (path length to the 1 s waypoint
                       / 1 s - speed).
Each scenario row also gets driving-quality metrics of the SDC over the simulated steps:
ade / fde (m, distance to its logged position, steps valid in both), progress (simulated / logged
path length), mean |jerk| (m/s^3) and mean |steering rate| (1/m/s) of the applied actions.
"""
import argparse, json, os, sys, tempfile

import jax
from jax import numpy as jnp
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "WaymoOfflineRL"))
from src.stage_4_evaluation import run_evaluation as ev
from src.stage_2_7_transformer_bc.networks import TransformerBCModel
from waymax import agents, datatypes, dynamics
from waymax.dynamics import abstract_dynamics
from fast_features import FastFeaturizer
import spatial_route
import policy

# Feature variant per model type: the Transformer BC (bct) was trained on stage 2.6 features.
FEATURE_VARIANT = "unified"
# CQL state normalization (mean, std dicts on the policy device); None = feed raw states.
STATE_STATS = None
# --model_type expert: jitted Waymax expert actor (logged SDC actions via inverse dynamics).
EXPERT = None
# --ego_history mean: raw ego vector whose accel / yaw_rate entries replace the real ones.
EGO_MEAN = None
ROUTE_MEAN = None  # --route mean: training-mean route replacing the logged future waypoints
ROUTE_MODE = "log"  # --route spatial: timing-free route (spatial_route.py) computed by FastFeaturizer
GOAL_MEAN = None  # --goal mean: training mean of rules[0:3]
SIM_AGENTS = "log"
TRACKER = None  # (lookahead s, accel gain) for --model_type tracker
EXTRAS = []  # per-rollout driving metrics, in scenario order


def idm_step(env, state, sdc_action, idm_mask, desired_vel, capped=False):
    """env.step with the vehicles in idm_mask driven by IDMRoutePolicy. With idm_mask all False
    this is env.step exactly (dynamics.forward = compute_update + apply_trajectory_update_to_state,
    SDC controlled, objects injected as logged)."""
    n = state.num_objects
    is_sdc = state.object_metadata.is_sdc
    sdc = jnp.argmax(is_sdc)
    action = datatypes.Action(data=jnp.zeros((n, 2)).at[sdc].set(sdc_action),
                              valid=jnp.zeros((n, 1), dtype=bool).at[sdc].set(True))
    current = datatypes.dynamic_slice(state.sim_trajectory, state.timestep, 1, axis=-1)
    upd_sdc = env.dynamics.compute_update(action, current)
    upd_idm = agents.IDMRoutePolicy(desired_vel=desired_vel).update_trajectory(state)
    if capped:
        log = datatypes.dynamic_slice(state.log_trajectory, state.timestep + 1, 1, axis=-1)
        ahead = log.valid & ((upd_idm.x - log.x) * jnp.cos(log.yaw) + (upd_idm.y - log.y) * jnp.sin(log.yaw) > 0)
        upd_log = datatypes.TrajectoryUpdate(x=log.x, y=log.y, yaw=log.yaw, vel_x=log.vel_x, vel_y=log.vel_y, valid=log.valid)
        upd_idm = jax.tree_util.tree_map(lambda a, b: jnp.where(ahead, a, b), upd_log, upd_idm)
    upd = jax.tree_util.tree_map(lambda a, b: jnp.where(is_sdc[:, None], a, b), upd_sdc, upd_idm)
    log_next_valid = datatypes.dynamic_slice(state.log_trajectory.valid, state.timestep + 1, 1, axis=-1)[:, 0]
    controlled = is_sdc | (idm_mask & current.valid[:, 0] & log_next_valid)
    traj = abstract_dynamics.apply_trajectory_update_to_state(
        upd, state.sim_trajectory, state.log_trajectory, controlled, state.timestep,
        allow_object_injection=env.config.allow_new_objects_after_warmup)
    return state.replace(sim_trajectory=traj, timestep=state.timestep + 1)


def idm_agents(state):
    """Moving vehicles other than the SDC, and their desired speed (max logged speed)."""
    log = state.log_trajectory
    speed = jnp.where(log.valid, jnp.sqrt(log.vel_x ** 2 + log.vel_y ** 2), 0.0).max(axis=-1)
    mask = (state.object_metadata.object_types == 1) & ~state.object_metadata.is_sdc & (speed >= 1.0)
    return mask, jnp.maximum(speed, 1.0)


def tracker_action(feat, lookahead_s, accel_gain):
    route, v = feat['route'].astype(np.float64), float(feat['ego'][0])
    pts = np.vstack([np.zeros(2), route])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    accel = accel_gain * (arc[2] / 1.0 - v)  # route[1] is the logged position 1 s ahead
    if arc[-1] < 0.5:
        return np.array([accel, 0.0], dtype=np.float32)
    L = min(np.clip(lookahead_s * v, 3.0, 25.0), arc[-1])
    i = min(int(np.searchsorted(arc, L)), len(arc) - 1)
    w = (L - arc[i - 1]) / max(seg[i - 1], 1e-9)
    x, y = pts[i - 1] + w * (pts[i] - pts[i - 1])
    kappa = 2 * y / max(x * x + y * y, 1e-6)
    return np.array([accel, kappa], dtype=np.float32)


def driving_metrics(state, sdc, actions, first_step):
    sim, log = state.sim_trajectory, state.log_trajectory
    t = np.arange(first_step + 1, sim.num_timesteps)
    valid = np.asarray(sim.valid[sdc, t] & log.valid[sdc, t])
    d = np.linalg.norm(np.asarray(sim.xy[sdc, t] - log.xy[sdc, t]), axis=-1)
    steps = np.arange(first_step, sim.num_timesteps)
    path = lambda xy, v: float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=-1)[v[1:] & v[:-1]]))
    sim_len = path(np.asarray(sim.xy[sdc, steps]), np.asarray(sim.valid[sdc, steps]))
    log_len = path(np.asarray(log.xy[sdc, steps]), np.asarray(log.valid[sdc, steps]))
    a = np.asarray(actions, dtype=np.float64)
    # progress along the logged path (projection of the final position; EasyChauffeur-style arrival)
    lv = np.asarray(log.valid[sdc, steps])
    fin = np.asarray(sim.xy[sdc, -1]) if bool(sim.valid[sdc, -1]) else None
    rp = None if fin is None or lv.sum() < 2 else spatial_route.route_progress(np.asarray(log.xy[sdc, steps])[lv], fin)
    return {'ade': float(d[valid].mean()) if valid.any() else None,
            'route_progress': rp,
            'fde': float(d[valid][-1]) if valid.any() else None,
            'progress': sim_len / log_len if log_len > 1.0 else None,
            'jerk': float(np.abs(np.diff(a[:, 0])).mean() / 0.1),
            'steer_rate': float(np.abs(np.diff(a[:, 1])).mean() / 0.1)}


def run_single_rollout(env, initial_state, model, model_type, config, map_data_dict):
    """Upstream run_single_rollout with FastFeaturizer in place of state_to_feature_dict."""
    current_state = env.reset(initial_state)
    featurize = FastFeaturizer(current_state, map_data_dict, config, variant=FEATURE_VARIANT, route_mode=ROUTE_MODE)
    sdc_index = featurize.sdc
    first_step = int(current_state.timestep)
    jit_step = jax.jit(env.step)
    if SIM_AGENTS != "log":
        idm_mask, desired_vel = idm_agents(current_state)
        jit_idm = jax.jit(lambda st, a: idm_step(env, st, a, idm_mask, desired_vel, capped=SIM_AGENTS == "idm_capped"))
    actions = []

    for _ in range(current_state.remaining_timesteps):
        if EXPERT is not None:
            action_kinematic = EXPERT(current_state).action.data[sdc_index]
        elif TRACKER is not None:
            action_kinematic = tracker_action(featurize(current_state), *TRACKER)
        else:
            action_kinematic = policy_action(model, model_type, config, featurize(current_state))
        actions.append(np.clip(np.asarray(action_kinematic), env.dynamics.action_spec().minimum,
                               env.dynamics.action_spec().maximum))

        if SIM_AGENTS != "log":
            current_state = jit_idm(current_state, jnp.asarray(action_kinematic))
            continue
        all_agent_actions = jnp.zeros((current_state.num_objects, 2))
        final_action_data = all_agent_actions.at[sdc_index].set(action_kinematic)
        action_valid_mask = jnp.zeros((current_state.num_objects, 1), dtype=bool).at[sdc_index].set(True)
        current_state = jit_step(current_state, datatypes.Action(data=final_action_data, valid=action_valid_mask))

    EXTRAS.append(driving_metrics(current_state, sdc_index, actions, first_step))
    return current_state


def policy_action(model, model_type, config, feature_dict):
    if EGO_MEAN is not None:
        feature_dict = dict(feature_dict, ego=np.concatenate([feature_dict['ego'][:1], EGO_MEAN[1:]]).astype(np.float32))
    if ROUTE_MEAN is not None:
        feature_dict = dict(feature_dict, route=ROUTE_MEAN)
    if GOAL_MEAN is not None:
        feature_dict = dict(feature_dict, rules=np.concatenate([GOAL_MEAN, feature_dict['rules'][3:]]).astype(np.float32))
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
        return action_tensor.squeeze(0).cpu().numpy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Closed-loop evaluation (fast featurizer).")
    parser.add_argument('--model_type', type=str, required=True, choices=['bcs', 'bct', 'cql', 'expert', 'tracker'],
                        help="bcs: MLP BC, bct: Transformer BC (stage 2.7), cql: CQL actor, expert: logged replay, "
                             "tracker: pure pursuit on the route input")
    parser.add_argument('--checkpoint_path', type=str, default=None, help="required unless --model_type expert")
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
    parser.add_argument('--arch', default='mlp', choices=policy.ARCHS, help="cql: actor backbone (policy.py)")
    parser.add_argument('--depth', type=int, default=policy.BASE_DEPTH, help="cql: actor depth (policy.py)")
    parser.add_argument('--ego_history', choices=['real', 'mean'], default='real',
                        help="cql: 'mean' feeds ego accel / yaw_rate as their training mean (--ego_dropout 1.0 runs)")
    parser.add_argument('--route', choices=['log', 'mean', 'spatial'], default='log',
                        help="cql: 'mean' feeds the route as its training mean (--drop_route runs); "
                             "'spatial' the timing-free route (--route_input spatial runs)")
    parser.add_argument('--sim_agents', choices=['log', 'idm', 'idm_capped'], default='log',
                        help="other vehicles: log replay, IDM, or IDM never ahead of the log")
    parser.add_argument('--goal', choices=['log', 'mean'], default='log',
                        help="cql: 'mean' feeds the goal features rules[0:3] as their training mean (--drop_goal runs)")
    parser.add_argument('--pp_lookahead', type=float, default=1.0, help="tracker: lookahead time (s)")
    parser.add_argument('--pp_accel_gain', type=float, default=1.0, help="tracker: speed gain (1/s)")
    args = parser.parse_args()
    assert args.model_type in ('expert', 'tracker') or args.checkpoint_path, "--checkpoint_path is required"
    assert args.ego_history == 'real' or args.model_type == 'cql', "--ego_history mean: cql checkpoints only"
    assert args.route == 'log' or args.model_type == 'cql', "--route mean: cql checkpoints only"
    assert args.goal == 'log' or args.route in ('mean', 'spatial'), "--goal mean: with --route mean / spatial only"
    SIM_AGENTS = args.sim_agents
    print(f"sim agents: {SIM_AGENTS}, ego history: {args.ego_history}")
    # cql checkpoints (CQL and bca runs) hold a policy.py actor; upstream main() builds CQL_Actor(config)
    ev.CQL_Actor = lambda c: policy.sized_actor(c, args.width, args.depth, args.arch)
    if args.upstream_features:
        assert args.model_type in ('bcs', 'cql'), "--upstream_features applies to bcs/cql"
        FEATURE_VARIANT = "unified_upstream"
    elif args.model_type == 'cql':
        stats = torch.load(args.state_stats, weights_only=True)
        device = ev.TrainingConfig().device
        STATE_STATS = ({k: v.to(device) for k, v in stats['mean'].items()},
                       {k: v.to(device) for k, v in stats['std'].items()})
        print(f"cql states normalized with {args.state_stats}")
        if args.ego_history == 'mean':
            EGO_MEAN = stats['mean']['ego'].cpu().numpy().astype(np.float32)
            print(f"ego accel / yaw_rate fed as training mean {EGO_MEAN[1:].tolist()}")
        assert (stats.get('route_input', 'log') == 'spatial') == (args.route == 'spatial'), \
            f"--route {args.route} with stats for route_input {stats.get('route_input', 'log')}"
        if args.route == 'spatial':
            ROUTE_MODE = 'spatial'
            print("route: timing-free (spatial_route.py)")
        if args.route == 'mean':
            ROUTE_MEAN = stats['mean']['route'].cpu().numpy().astype(np.float32)
        if args.goal == 'mean':
            GOAL_MEAN = stats['mean']['rules'][:3].cpu().numpy().astype(np.float32)
            print("goal features fed as their training mean")
            print("route fed as its training mean")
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
    model_type = args.model_type
    if args.model_type in ('expert', 'tracker'):
        if args.model_type == 'expert':
            actor = agents.create_expert_actor(dynamics.InvertibleBicycleModel())
            EXPERT = jax.jit(lambda st: actor.select_action({}, st, None, None))
        else:
            TRACKER = (args.pp_lookahead, args.pp_accel_gain)
            print(f"tracker: lookahead {args.pp_lookahead} s, accel gain {args.pp_accel_gain}")
        # Upstream main() always loads a bcs/cql model, so give it an empty one to load.
        ev.StructuredMLP_BC_Model = lambda c: torch.nn.Module()
        args.checkpoint_path = os.path.join(tempfile.mkdtemp(prefix="expert_"), "empty.pth")
        torch.save({}, args.checkpoint_path)
        args.model_type = 'bcs'
        ev.main(args)
        summary = json.load(open(args.output_path))
        summary['checkpoint_path'] = None
    elif args.model_type == 'bct':
        # Upstream main() only knows bcs/cql; a bct checkpoint is a plain state dict like bcs
        # and the model has the same call signature, so load it through the bcs path.
        ev.StructuredMLP_BC_Model = TransformerBCModel
        FEATURE_VARIANT = "stage26"
        args.model_type = 'bcs'
        ev.main(args)
        summary = json.load(open(args.output_path))
    else:
        ev.main(args)
        summary = json.load(open(args.output_path))
    # record the real model type, the evaluation options and the driving metrics in the saved summary
    summary['model_type'] = model_type
    summary['sim_agents'], summary['ego_history'], summary['route'] = args.sim_agents, args.ego_history, args.route
    summary['goal'] = args.goal
    if model_type == 'tracker':
        summary['tracker'] = {'lookahead_s': args.pp_lookahead, 'accel_gain': args.pp_accel_gain}
    rows = [r for r in summary['per_scenario_results'] if 'error' not in r]
    if len(rows) == len(EXTRAS):
        for r, x in zip(rows, EXTRAS):
            r.update(x)
    else:
        print(f"WARNING: {len(EXTRAS)} rollouts for {len(rows)} results; driving metrics not saved")
    json.dump(summary, open(args.output_path, 'w'), indent=4)
