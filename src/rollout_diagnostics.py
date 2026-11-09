"""Per-scenario rollout diagnostics: how a policy fails, not just whether it does.

Reruns evaluate.py's closed-loop rollout (same env, features, normalization; deterministic on
CPU, so collided/off_road/goal match the eval JSON) and records, for the SDC over the simulated
steps, against the logged trajectory:
  progress      simulated path length / logged path length
  speed_ratio   mean simulated speed / mean logged speed
  stuck_frac    fraction of steps with sim speed < 0.5 m/s while the log moves > 2 m/s
  max_dev, final_dev   max / final distance to the logged position at the same step (m)
  max_speed     max simulated speed (m/s), log_max_speed for reference

Usage: python rollout_diagnostics.py --checkpoint_path RUN/model.pth --state_stats RUN/state_stats_structured.pt \
           --width 256 --depth 4 --scenario_list ../splits/val.txt --out OUT.csv [--num N]
"""
import argparse, os, sys

import numpy as np
import pandas as pd
import torch
from jax import numpy as jnp
from tqdm import tqdm

import evaluate as E
import policy
from evaluate import ev

FIRST_SIM_STEP = 11  # WOMD current_time_index 10


def diagnostics(final, sdc):
    sim, log = final.sim_trajectory, final.log_trajectory
    steps = slice(FIRST_SIM_STEP - 1, None)  # include the last logged step as the start point
    xy_s, xy_l = np.asarray(sim.xy[sdc, steps]), np.asarray(log.xy[sdc, steps])
    ok = np.asarray(sim.valid[sdc, steps]) & np.asarray(log.valid[sdc, steps])
    v_s = np.hypot(np.asarray(sim.vel_x[sdc, steps]), np.asarray(sim.vel_y[sdc, steps]))
    v_l = np.hypot(np.asarray(log.vel_x[sdc, steps]), np.asarray(log.vel_y[sdc, steps]))
    seg = ok[1:] & ok[:-1]
    path = lambda xy: np.linalg.norm(np.diff(xy, axis=0), axis=1)[seg].sum()
    dev = np.linalg.norm(xy_s - xy_l, axis=1)[ok]
    log_len, log_v = path(xy_l), v_l[ok].mean()
    return dict(
        progress=path(xy_s) / log_len if log_len > 1.0 else np.nan,
        speed_ratio=v_s[ok].mean() / log_v if log_v > 0.5 else np.nan,
        stuck_frac=((v_s < 0.5) & (v_l > 2.0))[ok].mean(),
        max_dev=dev.max(), final_dev=dev[-1],
        max_speed=v_s[ok].max(), log_max_speed=v_l[ok].max(), log_path=log_len)


def main(args):
    config = ev.TrainingConfig()
    stats = torch.load(args.state_stats, weights_only=True)
    E.STATE_STATS = ({k: v.to(config.device) for k, v in stats["mean"].items()},
                     {k: v.to(config.device) for k, v in stats["std"].items()})
    model = policy.sized_actor(config, args.width, args.depth)
    model.load_state_dict(torch.load(args.checkpoint_path, map_location=config.device)["actor_state_dict"])
    model.to(config.device).eval()

    ids = open(args.scenario_list).read().split()
    ids = sorted(ids)[: args.num] if args.num > 0 else sorted(ids)
    dyn = ev.dynamics.InvertibleBicycleModel()
    rows = []
    for sid in tqdm(ids, mininterval=60):
        data = np.load(os.path.join(args.scenario_dir, sid + ".npz"), allow_pickle=True)
        init = ev.construct_state_from_npz(data)
        env = ev._env.MultiAgentEnvironment(dynamics_model=dyn, config=ev._config.EnvironmentConfig(
            max_num_objects=init.num_objects, controlled_object=ev._config.ObjectType.SDC,
            metrics=ev._config.MetricsConfig(), rewards=ev._config.LinearCombinationRewardConfig(rewards={})))
        final = E.run_single_rollout(env, init, model, "cql", config, data["map_data"].item())
        sdc = int(jnp.argmax(final.object_metadata.is_sdc))
        rows.append(dict(scenario_id=sid, collided=ev.metrics.check_collision(final, sdc),
                         off_road=ev.metrics.check_off_road(final, sdc),
                         goal_completed=ev.metrics.check_goal_completion(final, sdc), **diagnostics(final, sdc)))
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"saved {len(rows)} scenarios to {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint_path", required=True)
    p.add_argument("--state_stats", required=True)
    p.add_argument("--width", type=int, default=policy.BASE_WIDTH)
    p.add_argument("--depth", type=int, default=policy.BASE_DEPTH)
    p.add_argument("--scenario_dir", default=os.path.expanduser("~/WaymoOfflineAgent/data/processed_validation"))
    p.add_argument("--scenario_list", required=True)
    p.add_argument("--num", type=int, default=-1)
    p.add_argument("--out", required=True)
    main(p.parse_args())
