"""Sanity check: replay the logged expert through the evaluation env and metrics.

Expert driving should almost never collide or leave the road, so this validates
the simulator setup and both metric implementations (repo vs. Waymax built-in).
Optionally also evaluates a BC checkpoint with the Waymax metrics for comparison.

Usage: python sanity_expert.py --scenario_dir DIR --num 50 --out results.csv
"""
import argparse, glob, os, sys, time
import numpy as np
import pandas as pd
import jax
from jax import numpy as jnp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "WaymoOfflineRL"))
from src.shared.utils import construct_state_from_npz
import src.stage_4_evaluation.metrics as repo_metrics
from waymax import agents, config as _config, dynamics, env as _env

ROAD_EDGE_TYPES = (15, 16)


def expert_rollout(env, actor, state):
    state = env.reset(state)
    step = jax.jit(env.step)
    select = jax.jit(actor.select_action)
    sdc = int(jnp.argmax(state.object_metadata.is_sdc))
    per_step = {"overlap": [], "offroad": []}
    for _ in range(int(state.remaining_timesteps)):
        out = select({}, state, None, None)
        state = step(state, out.action)
        m = env.metrics(state)
        for k in per_step:
            per_step[k].append(bool(m[k].value[sdc] > 0) and bool(m[k].valid[sdc]))
    return state, sdc, {k: any(v) for k, v in per_step.items()}


def main(args):
    files = sorted(glob.glob(os.path.join(args.scenario_dir, "*.npz")))[: args.num]
    dyn = dynamics.InvertibleBicycleModel()
    actor = agents.create_expert_actor(dyn)
    rows = []
    for f in files:
        t0 = time.time()
        try:
            state = construct_state_from_npz(np.load(f, allow_pickle=True))
            cfg = _config.EnvironmentConfig(
                max_num_objects=state.num_objects,
                controlled_object=_config.ObjectType.SDC,
                metrics=_config.MetricsConfig(metrics_to_run=("overlap", "offroad")),
                rewards=_config.LinearCombinationRewardConfig(rewards={}),
            )
            env = _env.MultiAgentEnvironment(dynamics_model=dyn, config=cfg)
            final, sdc, wm = expert_rollout(env, actor, state)
            n_edge = int(jnp.isin(final.roadgraph_points.types, jnp.array(ROAD_EDGE_TYPES)).sum())
            rows.append(dict(
                scenario=os.path.basename(f)[:-4],
                repo_collision=repo_metrics.check_collision(final, sdc),
                repo_offroad=repo_metrics.check_off_road(final, sdc),
                repo_goal=repo_metrics.check_goal_completion(final, sdc),
                waymax_overlap=wm["overlap"], waymax_offroad=wm["offroad"],
                n_road_edge_points=n_edge,
                rg_types=",".join(map(str, np.unique(np.asarray(final.roadgraph_points.types)).tolist())),
                seconds=round(time.time() - t0, 1)))
        except Exception as e:  # keep going; report at the end
            rows.append(dict(scenario=os.path.basename(f)[:-4], error=repr(e)[:200]))
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    num = [c for c in ["repo_collision", "repo_offroad", "repo_goal", "waymax_overlap", "waymax_offroad"] if c in df]
    print("\n=== EXPERT REPLAY SUMMARY (% of scenarios) ===")
    print((df[num].astype(float).mean() * 100).round(1).to_string())
    print("scenarios:", len(df), "| errors:", int(df.get("error", pd.Series(dtype=str)).notna().sum()),
          "| median s/scenario:", df.get("seconds", pd.Series([np.nan])).median())
    print("road-edge points per scenario (min/median):", df.n_road_edge_points.min(), df.n_road_edge_points.median())
    print("roadgraph type ids seen:", sorted({int(t) for s in df.rg_types.dropna() for t in s.split(",")}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scenario_dir", required=True)
    p.add_argument("--num", type=int, default=50)
    p.add_argument("--out", required=True)
    main(p.parse_args())
