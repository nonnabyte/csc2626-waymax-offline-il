"""Plot rollouts the fixed off-road metric flagged (and some it didn't), to check by eye.

Re-runs the policy on scenarios from an evaluation JSON and draws road edges, lanes, the
logged SDC path, the policy's path, and the SDC box at its first off-road step.

Usage: python render_offroad.py --results EVAL.json --checkpoint PATH --out DIR [--n 6]
"""
import argparse, json, os, sys
import numpy as np
import jax
from jax import numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "WaymoOfflineRL"))
from src.shared.utils import construct_state_from_npz, TrainingConfig
from src.stage_4_evaluation import run_evaluation as ev
from waymax import config as _config, dynamics, env as _env
from waymax.metrics import roadgraph as roadgraph_metrics
from evaluate import run_single_rollout

FIRST_SIM_STEP = 11


def rollout(path, model, config):
    data = np.load(path, allow_pickle=True)
    map_data = data["map_data"].item()
    state = construct_state_from_npz(data)
    env = _env.MultiAgentEnvironment(dynamics_model=dynamics.InvertibleBicycleModel(), config=_config.EnvironmentConfig(
        max_num_objects=state.num_objects, controlled_object=_config.ObjectType.SDC,
        metrics=_config.MetricsConfig(), rewards=_config.LinearCombinationRewardConfig(rewards={})))
    return run_single_rollout(env, state, model, "bcs", config, map_data)


def plot(final, title, out_path):
    sdc = int(jnp.argmax(final.object_metadata.is_sdc))
    traj = jax.tree_util.tree_map(lambda x: x[sdc, :, None, None], final.sim_trajectory)
    off = np.array(jax.vmap(lambda tr: roadgraph_metrics.is_offroad(tr, final.roadgraph_points))(traj)[:, 0])
    off[:FIRST_SIM_STEP] = False
    rg = jax.device_get(final.roadgraph_points)
    sim, log = jax.device_get(final.sim_trajectory), jax.device_get(final.log_trajectory)

    fig, ax = plt.subplots(figsize=(7, 7))
    for t, style in [((1, 2, 3), dict(c="0.85", s=1)), ((15, 16), dict(c="k", s=2))]:
        m = np.isin(rg.types, t) & rg.valid
        ax.scatter(rg.x[m], rg.y[m], **style)
    v = log.valid[sdc]
    ax.plot(log.x[sdc][v], log.y[sdc][v], "g--", lw=2, label="logged (human)")
    ax.plot(sim.x[sdc, FIRST_SIM_STEP - 1:], sim.y[sdc, FIRST_SIM_STEP - 1:], "b-", lw=2, label="policy")
    ax.scatter(sim.x[sdc][off], sim.y[sdc][off], c="r", s=12, zorder=5, label="off-road steps")
    if off.any():
        t = int(np.argmax(off))
        corners = np.asarray(final.sim_trajectory.bbox_corners[sdc, t])
        ax.fill(corners[:, 0], corners[:, 1], color="r", alpha=0.5, zorder=6)
        title += f" | first off-road step {t}, {int(off.sum())} steps off"
    xs = np.concatenate([sim.x[sdc, FIRST_SIM_STEP - 1:], log.x[sdc][v]])
    ys = np.concatenate([sim.y[sdc, FIRST_SIM_STEP - 1:], log.y[sdc][v]])
    pad = 25
    ax.set_xlim(xs.min() - pad, xs.max() + pad); ax.set_ylim(ys.min() - pad, ys.max() + pad)
    ax.set_aspect("equal"); ax.legend(loc="best", fontsize=8); ax.set_title(title, fontsize=9)
    fig.tight_layout(); fig.savefig(out_path, dpi=110); plt.close(fig)


def main(args):
    results = json.load(open(args.results))["per_scenario_results"]
    flagged = [r["scenario_id"] for r in results if r.get("off_road")][: args.n]
    clean = [r["scenario_id"] for r in results if r.get("off_road") is False][: max(2, args.n // 3)]
    config = TrainingConfig()
    model = ev.StructuredMLP_BC_Model(config)
    model.load_state_dict(torch.load(args.checkpoint, map_location=config.device))
    model.to(config.device).eval()
    os.makedirs(args.out, exist_ok=True)
    for tag, ids in [("offroad", flagged), ("onroad", clean)]:
        for sid in ids:
            final = rollout(os.path.join(args.scenario_dir, sid + ".npz"), model, config)
            plot(final, f"{sid} ({tag} by metric)", os.path.join(args.out, f"{tag}_{sid}.png"))
            print("wrote", tag, sid, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--scenario_dir", default=os.path.expanduser("~/WaymoOfflineAgent/data/processed_validation"))
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=6)
    main(p.parse_args())
