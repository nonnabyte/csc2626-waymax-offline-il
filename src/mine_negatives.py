"""Arm 3 negative mining: perturb the expert, execute in Waymax, keep the failures.

For K random logged timesteps t of each mined training scenario, the SDC is branched from the
logged state at t (built like Waymax env.reset with init_steps = t + 1) and driven for H steps
with the expert's own (packed, clipped) actions a*_t .. a*_{t+H-1} plus a constant offset
delta, for every delta in DELTAS; every other object replays its log, as in evaluation.
delta = 0 is the control. A candidate fails if the SDC collides or goes off-road at any step
t+1 .. t+H, with the per-step tests of the evaluation metrics (stage_4 metrics.check_collision
and the fixed check_off_road). The negative action for the training state at t is a*_t + delta.

Only steering offsets and positive acceleration offsets: other agents replay their logs and
do not react, so a braking offset would be "punished" by being rear-ended.

The packed labels are log-to-log inverses, so replaying them open loop drifts from the log
(the Waymax expert actor instead tracks sim -> log[t+1] each step, which would also cancel any
offset). control_dev records the control branch's max distance from the logged SDC position;
training uses states whose control branch is clean and stays close to the log, so a failure is
caused by the offset rather than by drift.

Output (one .npz per shard): sample_idx (global index into packed/cql_train), t, and per
candidate collided / offroad (bool) and first_fail (step after t, 0 = none), control_dev (m),
plus DELTAS and H.

Usage: python mine_negatives.py --out DIR --num_scenarios 20000 --shard I --num_shards N
"""
import argparse, json, os, sys, time

import numpy as np
import jax
from jax import numpy as jnp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "WaymoOfflineRL"))
from src.shared.utils import construct_state_from_npz
from waymax import config as _config, datatypes, dynamics, env as _env
from waymax.metrics import roadgraph as roadgraph_metrics
from waymax.utils import geometry

H = 20  # steps per branch (2 s)
DELTAS = np.array([[0.0, 0.0]] + [[0.0, s * d] for d in (0.01, 0.02, 0.04, 0.08) for s in (-1, 1)]
                  + [[a, 0.0] for a in (1.0, 2.0, 4.0)], np.float32)  # [accel, steering]
MIN_ACCEL, MAX_ACCEL, MAX_STEERING = -10.0, 8.0, 0.8  # TrainingConfig action limits
PACKED = os.path.expanduser("~/WaymoOfflineAgent/data/packed/cql_train")
SCENARIOS = os.path.expanduser("~/WaymoOfflineAgent/data/processed_training")


def failures_per_step(state, sdc):
    """Per-timestep (collided, offroad) of the SDC in state.sim_trajectory: the terms that
    metrics.check_collision / check_off_road reduce with any()."""
    traj = state.sim_trajectory
    boxes = traj.stack_fields(["x", "y", "length", "width", "yaw"])
    others = jnp.arange(state.num_objects) != sdc

    def collided_at(t):
        overlap = jax.vmap(geometry.has_overlap, in_axes=(None, 0))(boxes[sdc, t], boxes[:, t])
        return jnp.any(overlap & traj.valid[:, t] & others)

    collided = jax.vmap(collided_at)(jnp.arange(traj.num_timesteps))
    sdc_traj = jax.tree_util.tree_map(lambda x: x[sdc, :, None, None], traj)
    offroad = jax.vmap(lambda tr: roadgraph_metrics.is_offroad(tr, state.roadgraph_points))(sdc_traj)[:, 0]
    return collided, offroad & traj.valid[sdc]


def branch_state(state, t):
    """Logged state at timestep t: env.reset with init_steps = t + 1."""
    uninit = state.replace(timestep=jnp.array(-1, jnp.int32),
                           sim_trajectory=datatypes.fill_invalid_trajectory(state.log_trajectory))
    return datatypes.update_state_by_log(uninit, t + 1)


def make_rollout(env):
    """jit(vmap over candidates): drive the SDC with seq (H, 2) from state; final state's
    per-step failures and the final state itself."""
    def run(state, seq, sdc):
        n = state.num_objects

        def body(st, a):
            action = datatypes.Action(data=jnp.zeros((n, 2)).at[sdc].set(a),
                                      valid=jnp.zeros((n, 1), dtype=bool).at[sdc].set(True))
            nxt = env.step(st, action)
            return nxt.replace(timestep=nxt.timestep.astype(jnp.int32)), None

        final, _ = jax.lax.scan(body, state.replace(timestep=state.timestep.astype(jnp.int32)), seq)
        collided, offroad = failures_per_step(final, sdc)
        return collided, offroad, final

    return jax.jit(jax.vmap(run, in_axes=(None, 0, None)))


def make_env(state):
    """Same environment as the evaluation (stage_4 run_evaluation.main)."""
    cfg = _config.EnvironmentConfig(
        max_num_objects=state.num_objects, controlled_object=_config.ObjectType.SDC,
        metrics=_config.MetricsConfig(), rewards=_config.LinearCombinationRewardConfig(rewards={}))
    return _env.MultiAgentEnvironment(dynamics_model=dynamics.InvertibleBicycleModel(), config=cfg)


def candidate_actions(expert_seq):
    """(C, H, 2) = expert actions + each delta, clipped to the action limits."""
    a = expert_seq[None] + DELTAS[:, None, :]
    return np.stack([np.clip(a[..., 0], MIN_ACCEL, MAX_ACCEL), np.clip(a[..., 1], -MAX_STEERING, MAX_STEERING)], -1)


class Packed:
    """Read-only memmap of the packed training actions / timesteps (no state fields needed)."""

    def __init__(self, path=PACKED):
        meta = json.load(open(os.path.join(path, "meta.json")))
        n = meta["n_samples"]
        self.action = np.memmap(os.path.join(path, "action.bin"), np.float32, "r", shape=(n, 2))
        self.timestep = np.memmap(os.path.join(path, "timestep.bin"), np.int16, "r", shape=(n,))
        self.offsets = np.load(os.path.join(path, "offsets.npy"))
        self.ids = open(os.path.join(path, "scenario_ids.txt")).read().split()

    def scenario(self, i):
        """{timestep: global sample index} and the actions of scenario i."""
        o0, o1 = self.offsets[i], self.offsets[i + 1]
        return {int(t): o0 + j for j, t in enumerate(self.timestep[o0:o1])}, np.asarray(self.action[o0:o1])


def eligible_timesteps(index, log_valid_sdc):
    """t whose actions t .. t+H-1 are all packed and where the logged SDC is valid t .. t+H."""
    return [t for t in sorted(index) if t + H <= 90 and all(t + k in index for k in range(H))
            and log_valid_sdc[t:t + H + 1].all()]


def mine_scenario(packed, i, k, rng):
    index, actions = packed.scenario(i)
    o0 = packed.offsets[i]
    data = np.load(os.path.join(SCENARIOS, packed.ids[i] + ".npz"), allow_pickle=True)
    state = construct_state_from_npz(data)
    sdc = int(jnp.argmax(state.object_metadata.is_sdc))
    ts = eligible_timesteps(index, np.asarray(state.log_trajectory.valid[sdc]))
    if not ts:
        return []
    rollout = make_rollout(make_env(state))
    rows = []
    for t in sorted(rng.choice(ts, size=min(k, len(ts)), replace=False)):
        seq = np.stack([actions[index[t + j] - o0] for j in range(H)])
        collided, offroad, final = rollout(branch_state(state, int(t)), jnp.asarray(candidate_actions(seq)), sdc)
        win = slice(t + 1, t + H + 1)
        dev = np.linalg.norm(np.asarray(final.sim_trajectory.xy[0, sdc, win] - final.log_trajectory.xy[0, sdc, win]), axis=-1)
        c, o = np.asarray(collided)[:, win], np.asarray(offroad)[:, win]
        fail = c | o
        first = np.where(fail.any(1), fail.argmax(1) + 1, 0)
        rows.append(dict(sample_idx=index[t], t=t, collided=c.any(1), offroad=o.any(1), first_fail=first,
                         control_dev=dev.max()))
    return rows


def main(args):
    packed = Packed()
    order = np.random.default_rng(args.seed).permutation(len(packed.ids))[: args.num_scenarios]
    mine = order[args.shard::args.num_shards]
    print(f"shard {args.shard}/{args.num_shards}: {len(mine)} scenarios, K={args.k}, H={H}, "
          f"{len(DELTAS)} candidates", flush=True)
    rows, t0 = [], time.time()
    for j, i in enumerate(mine):
        rng = np.random.default_rng([args.seed, int(i)])
        try:
            rows += mine_scenario(packed, int(i), args.k, rng)
        except Exception as e:  # keep going; counted at the end
            print(f"ERROR scenario {packed.ids[i]}: {e!r}", flush=True)
        if (j + 1) % 100 == 0:
            print(f"  {j + 1}/{len(mine)} scenarios, {len(rows)} states ({(time.time() - t0) / 60:.1f} min)", flush=True)
    out = {k: np.array([r[k] for r in rows]) for k in ("sample_idx", "t", "collided", "offroad", "first_fail", "control_dev")}
    os.makedirs(args.out, exist_ok=True)
    np.savez(os.path.join(args.out, f"shard_{args.shard:03d}.npz"), deltas=DELTAS, H=H, **out)
    f = out["collided"] | out["offroad"]
    print(f"done: {len(rows)} states in {(time.time() - t0) / 60:.1f} min; control fails {f[:, 0].mean():.1%}; "
          f"per-candidate fail rate {np.round(f.mean(0), 3).tolist()}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--num_scenarios", type=int, default=20000)
    p.add_argument("--k", type=int, default=4, help="branched timesteps per scenario")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    main(p.parse_args())
