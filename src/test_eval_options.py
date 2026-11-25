"""Tests for evaluate.py's validation options (--sim_agents idm, --model_type tracker).

1. idm_step with no IDM vehicles is env.step exactly (bitwise sim trajectories over a full
   expert rollout), so the IDM path changes nothing but the other vehicles.
2. With IDM on, the SDC's own trajectory under the expert still matches env.step's until the
   first step any IDM vehicle deviates from its log, IDM vehicles deviate from their logs,
   static / non-vehicle objects and the not-yet-valid ones still follow the log.
3. tracker_action: straight route at the current speed -> zero accel and zero curvature;
   a route bending left -> positive curvature; far-ahead route -> positive accel.
Usage: python test_eval_options.py [N_SCENARIOS]
"""
import glob, os, sys

import jax
from jax import numpy as jnp
import numpy as np

import evaluate as E
from evaluate import ev
from waymax import agents, config as _config, datatypes, dynamics, env as _env

N = int(sys.argv[1]) if len(sys.argv) > 1 else 3
VAL = os.path.expanduser("~/WaymoOfflineAgent/data/processed_validation")


def make_env(state):
    cfg = _config.EnvironmentConfig(max_num_objects=state.num_objects, controlled_object=_config.ObjectType.SDC,
                                    metrics=_config.MetricsConfig(), rewards=_config.LinearCombinationRewardConfig(rewards={}))
    return _env.MultiAgentEnvironment(dynamics_model=dynamics.InvertibleBicycleModel(), config=cfg)


def rollout(env, state, step):
    expert = agents.create_expert_actor(dynamics.InvertibleBicycleModel())
    sel = jax.jit(lambda st: expert.select_action({}, st, None, None))
    sdc = int(jnp.argmax(state.object_metadata.is_sdc))
    states = [state]
    for _ in range(state.remaining_timesteps):
        a = sel(state).action.data[sdc]
        state = step(state, a)
        states.append(state)
    return states, sdc


def env_step(env):
    f = jax.jit(env.step)
    def step(st, a):
        n = st.num_objects
        sdc = int(jnp.argmax(st.object_metadata.is_sdc))
        return f(st, datatypes.Action(data=jnp.zeros((n, 2)).at[sdc].set(a), valid=jnp.zeros((n, 1), bool).at[sdc].set(True)))
    return step


def test_idm(files):
    for path in files:
        data = np.load(path, allow_pickle=True)
        init = ev.construct_state_from_npz(data)
        env = make_env(init)
        s0 = env.reset(init)
        ref, sdc = rollout(env, s0, env_step(env))
        none = jnp.zeros(s0.num_objects, bool)
        mask, vel = E.idm_agents(s0)
        off, _ = rollout(env, s0, jax.jit(lambda st, a: E.idm_step(env, st, a, none, vel)))
        for f in ("x", "y", "yaw", "vel_x", "vel_y", "valid"):
            assert np.array_equal(np.asarray(getattr(ref[-1].sim_trajectory, f)), np.asarray(getattr(off[-1].sim_trajectory, f))), f
        on, _ = rollout(env, s0, jax.jit(lambda st, a: E.idm_step(env, st, a, mask, vel)))
        st_ref, st_on = ref[-1].sim_trajectory, on[-1].sim_trajectory
        t0 = int(s0.timestep)
        dev = np.linalg.norm(np.asarray(st_on.xy - st_ref.xy), axis=-1)[:, t0:]  # (objects, steps)
        both = np.asarray(st_on.valid & st_ref.valid)[:, t0:]
        m = np.asarray(mask)
        others = ~m & ~np.asarray(s0.object_metadata.is_sdc)
        moved = (dev * both)[m].max(axis=1) if m.any() else np.zeros(0)
        assert np.all((dev * both)[others] == 0), "non-IDM objects must follow the log"
        assert np.array_equal(np.asarray(st_on.valid)[others], np.asarray(st_ref.valid)[others])
        first = np.argmax((dev * both)[m].max(axis=0) > 0) if m.any() and moved.max() > 0 else dev.shape[1]
        assert np.all(dev[np.asarray(s0.object_metadata.is_sdc)][0, :first + 1] == 0), "SDC must match until IDM deviates"
        cap, _ = rollout(env, s0, jax.jit(lambda st, a: E.idm_step(env, st, a, mask, vel, capped=True)))
        sc, lg = cap[-1].sim_trajectory, cap[-1].log_trajectory
        fwd = np.asarray((sc.x - lg.x) * jnp.cos(lg.yaw) + (sc.y - lg.y) * jnp.sin(lg.yaw))[:, t0 + 1:]
        okc = np.asarray(sc.valid & lg.valid)[:, t0 + 1:]
        assert (fwd * okc)[m].max(initial=0) < 1e-3, "capped IDM vehicle ahead of its log"
        devc = np.linalg.norm(np.asarray(sc.xy - lg.xy), axis=-1)[:, t0 + 1:] * okc
        assert np.all(devc[others] == 0)
        print(f"  capped: max ahead-of-log {(fwd * okc)[m].max(initial=0):.4f} m, max deviation {devc[m].max(initial=0):.1f} m "
              f"(median {np.median(devc[m].max(axis=1)) if m.any() else 0:.2f}); SDC final offset "
              f"{np.linalg.norm(np.asarray(sc.xy - st_ref.xy), axis=-1)[sdc, -1]:.2f} m")
        print(f"{os.path.basename(path)}: no-IDM step == env.step; {m.sum()} IDM vehicles, "
              f"max deviation from log {moved.max() if len(moved) else 0:.1f} m (median {np.median(moved) if len(moved) else 0:.1f}), "
              f"{others.sum()} objects on log; SDC final offset {dev[np.asarray(s0.object_metadata.is_sdc)][0, -1]:.2f} m")


def test_tracker():
    t = np.arange(1, 11) * 0.5
    straight = {'route': np.stack([10 * t, 0 * t], 1).astype(np.float32), 'ego': np.array([10, 0, 0], np.float32)}
    a = E.tracker_action(straight, 1.0, 1.0)
    assert abs(a[0]) < 1e-6 and abs(a[1]) < 1e-6, a
    r = 20.0  # left arc of radius 20 m at 10 m/s
    th = 10 * t / r
    left = {'route': np.stack([r * np.sin(th), r * (1 - np.cos(th))], 1).astype(np.float32), 'ego': np.array([10, 0, 0], np.float32)}
    a = E.tracker_action(left, 1.0, 1.0)
    assert 0.03 < a[1] < 0.07, a  # ~1/20
    fast = {'route': np.stack([15 * t, 0 * t], 1).astype(np.float32), 'ego': np.array([10, 0, 0], np.float32)}
    assert E.tracker_action(fast, 1.0, 2.0)[0] > 9, E.tracker_action(fast, 1.0, 2.0)
    stopped = {'route': np.zeros((10, 2), np.float32), 'ego': np.array([0, 0, 0], np.float32)}
    assert np.allclose(E.tracker_action(stopped, 1.0, 1.0), 0)
    print("tracker: straight 0/0, left arc curvature", round(float(E.tracker_action(left, 1.0, 1.0)[1]), 4), "(1/20 = 0.05), ok")


if __name__ == "__main__":
    test_tracker()
    test_idm(sorted(glob.glob(os.path.join(VAL, "*.npz")))[:N])
    print("all passed")
