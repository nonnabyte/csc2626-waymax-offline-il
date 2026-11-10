"""Checks for mine_negatives.py, on val scenarios (packed cql_val + processed_validation).

1. branch_state(state, 10) equals Waymax env.reset(state) (the evaluation's start state).
2. Bookkeeping: after an H-step branch from t the timestep is t+H, the SDC's sim trajectory
   equals the log up to t and is valid exactly through t+H.
3. Metric equivalence: on full-length rollouts from t=10 (control and perturbed), any() of
   failures_per_step equals stage_4 metrics.check_collision / check_off_road on the same state.
4. Control fidelity: the delta=0 branch (packed, clipped expert actions) stays on the log.
5. Label alignment: the packed action at t equals the Waymax expert actor's action at
   branch_state(t) (where sim == log, so sim->log[t+1] = log[t]->log[t+1]), after the
   dynamics' own action clip (Waymax InvertibleBicycleModel: |accel| <= 6, |steering| <= 0.3;
   the packed labels are clipped to the wider TrainingConfig limits).
6. Diagnostic only: open-loop replay of the packed labels for the whole rollout. Labels are
   log-to-log inverses, so open loop drifts; the Waymax expert actor (evaluate.py expert)
   tracks sim -> log[t+1] every step instead.

Usage: python test_mine_negatives.py [N_SCENARIOS]
"""
import json, os, sys

import numpy as np
import jax
from jax import numpy as jnp

N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
import mine_negatives as M
from waymax import agents
import src.stage_4_evaluation.metrics as metrics

VAL_PACKED = os.path.expanduser("~/WaymoOfflineAgent/data/packed/cql_val")
VAL_DIR = os.path.expanduser("~/WaymoOfflineAgent/data/processed_validation")
EXPERT_JSON = "/w/20262/mnonna/outputs/eval/expert_val.json"


def sim_clip(a):
    return np.array([np.clip(a[0], -6.0, 6.0), np.clip(a[1], -0.3, 0.3)])


def tree_equal(a, b):
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    return len(la) == len(lb) and all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(la, lb))


def main():
    packed = M.Packed(VAL_PACKED)
    expert = {r["scenario_id"]: r for r in json.load(open(EXPERT_JSON))["per_scenario_results"]}
    n_full, dev_max, open_loop, label_err = 0, [], [], []
    expert_actor = agents.create_expert_actor(M.dynamics.InvertibleBicycleModel())
    expert_action = jax.jit(lambda st: expert_actor.select_action({}, st, None, None).action.data)
    for i in range(N):
        sid = packed.ids[i]
        index, actions = packed.scenario(i)
        o0 = packed.offsets[i]
        state = M.construct_state_from_npz(np.load(os.path.join(VAL_DIR, sid + ".npz"), allow_pickle=True))
        sdc = int(jnp.argmax(state.object_metadata.is_sdc))
        env = M.make_env(state)
        rollout = M.make_rollout(env)

        # 1. start state
        assert tree_equal(M.branch_state(state, 10), env.reset(state)), sid

        # 3 + 5. full rollout from t=10, control and two perturbations
        if all(t in index for t in range(10, 90)):
            seq = np.stack([actions[index[t] - o0] for t in range(10, 90)])
            cand = M.candidate_actions(seq)[[0, 4, 8, 11]]  # control, steer +0.02, +0.08, accel +4
            coll, off, final = rollout(M.branch_state(state, 10), jnp.asarray(cand), sdc)
            for c in range(len(cand)):
                fc = jax.tree_util.tree_map(lambda x: x[c], final)
                assert bool(np.asarray(coll[c]).any()) == metrics.check_collision(fc, sdc), (sid, c)
                steps = np.arange(off.shape[1])
                assert bool((np.asarray(off[c]) & (steps >= 11)).any()) == metrics.check_off_road(fc, sdc), (sid, c)
            f0 = jax.tree_util.tree_map(lambda x: x[0], final)
            open_loop.append((metrics.check_collision(f0, sdc), metrics.check_off_road(f0, sdc),
                              metrics.check_goal_completion(f0, sdc), expert[sid]["is_success"]))
            n_full += 1

        # 5. label alignment at every packed timestep
        for t in sorted(index):
            if t + 1 <= 90 and state.log_trajectory.valid[sdc, t] and state.log_trajectory.valid[sdc, t + 1]:
                w = np.asarray(expert_action(M.branch_state(state, t))[sdc])
                label_err.append(np.abs(sim_clip(w) - sim_clip(actions[index[t] - o0])))

        # 2 + 4. an H-step branch from a random eligible t
        ts = M.eligible_timesteps(index, np.asarray(state.log_trajectory.valid[sdc]))
        if not ts:
            continue
        t = ts[len(ts) // 2]
        seq = np.stack([actions[index[t + j] - o0] for j in range(M.H)])
        _, _, final = rollout(M.branch_state(state, t), jnp.asarray(M.candidate_actions(seq)[:1]), sdc)
        f = jax.tree_util.tree_map(lambda x: x[0], final)
        assert int(f.timestep) == t + M.H, (sid, int(f.timestep), t)
        valid = np.asarray(f.sim_trajectory.valid[sdc])
        assert valid[: t + M.H + 1].all() and not valid[t + M.H + 1:].any(), sid
        sim_xy, log_xy = np.asarray(f.sim_trajectory.xy[sdc]), np.asarray(f.log_trajectory.xy[sdc])
        assert np.array_equal(sim_xy[: t + 1], log_xy[: t + 1]), sid
        dev_max.append(np.linalg.norm(sim_xy[t + 1: t + M.H + 1] - log_xy[t + 1: t + M.H + 1], axis=1).max())

    print(f"start state == env.reset: OK ({N} scenarios)")
    print(f"metric equivalence (4 candidates x {n_full} full rollouts): OK")
    print(f"bookkeeping: OK; control branch max deviation from log over {M.H} steps: "
          f"median {np.median(dev_max):.3f} m, max {np.max(dev_max):.3f} m ({len(dev_max)} branches)")
    label_err = np.array(label_err)
    print(f"label alignment: max |packed - expert actor| over {len(label_err)} steps: accel {label_err[:, 0].max():.2e}, "
          f"steer {label_err[:, 1].max():.2e}")
    assert label_err.max() < 1e-4
    ol = np.array(open_loop)
    print(f"diagnostic, open-loop label replay of {n_full} full rollouts: collision {ol[:, 0].mean():.0%}, "
          f"off-road {ol[:, 1].mean():.0%}, goal {ol[:, 2].mean():.0%} (tracking expert success {ol[:, 3].mean():.0%})")


if __name__ == "__main__":
    main()
