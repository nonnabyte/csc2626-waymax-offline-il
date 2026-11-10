"""Do the pose-perturbation training targets of augment.py actually recover? (sbc c2-c6)

From a logged val state at t (speed >= min_speed), the SDC is moved dy to its left and turned
by dth; then for H steps it drives with exactly the augment.py label rule, recomputed at each
step from the current sim pose: steering = expert label + kappa_pp(sim pose) - kappa_pp(log
pose), with the lookahead index found on the logged route (as in StrongBCAugment), and the
expert acceleration. The route at step t+k is the logged SDC positions at t+k+5 .. t+k+50
(every 5), as in preprocess.py. Other objects replay their logs.

Reported per perturbation, against the same start driven with the plain labels (no
correction): lateral offset from the logged position (in the log's frame) after 1/2/3 s, the
largest overshoot to the other side, and the collision / off-road rate over the H steps
(the evaluation's per-step tests, mine_negatives.failures_per_step).

Usage: python check_perturb_targets.py [N_SCENARIOS]
"""
import os, sys

import numpy as np
import jax
from jax import numpy as jnp
import torch

import mine_negatives as M
from augment import lookahead_index, pure_pursuit
from waymax import datatypes

N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
H, MIN_SPEED, MIN_LOOKAHEAD = 30, 2.0, 6.0
PERTURB = [(0.0, 0.0), (1.0, 0.0), (-1.0, 0.0), (0.0, 0.1), (0.0, -0.1), (1.0, 0.1), (2.0, 0.0)]
VAL_PACKED = os.path.expanduser("~/WaymoOfflineAgent/data/packed/cql_val")
VAL_DIR = os.path.expanduser("~/WaymoOfflineAgent/data/processed_validation")


def to_frame(points, pos, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    d = points - pos
    return np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], -1)


def route(log_xy, k):
    return log_xy[np.clip(np.arange(k + 5, k + 51, 5), 0, 90)]


def kappa(route_ego, idx=None):
    r = torch.from_numpy(route_ego[None].astype(np.float32))
    if idx is None:
        idx, ok = lookahead_index(r, MIN_LOOKAHEAD)
        return float(pure_pursuit(r, idx)), int(idx), bool(ok)
    return float(pure_pursuit(r, torch.tensor([idx])))


def perturb(state, sdc, t, dy, dth):
    tr = state.sim_trajectory
    yaw = tr.yaw[sdc, t]
    x = tr.x[sdc, t] - jnp.sin(yaw) * dy
    y = tr.y[sdc, t] + jnp.cos(yaw) * dy
    c, s = jnp.cos(dth), jnp.sin(dth)
    vx, vy = tr.vel_x[sdc, t], tr.vel_y[sdc, t]
    upd = dict(x=tr.x.at[sdc, t].set(x), y=tr.y.at[sdc, t].set(y), yaw=tr.yaw.at[sdc, t].set(yaw + dth),
               vel_x=tr.vel_x.at[sdc, t].set(c * vx - s * vy), vel_y=tr.vel_y.at[sdc, t].set(s * vx + c * vy))
    return state.replace(sim_trajectory=tr.replace(**upd))


def drive(env_step, state, sdc, t, labels, log_xy, log_yaw, correct):
    n = state.num_objects
    for k in range(t, t + H):
        a = labels[k].copy()
        if correct:
            pos = np.array([float(state.sim_trajectory.x[sdc, k]), float(state.sim_trajectory.y[sdc, k])])
            yaw = float(state.sim_trajectory.yaw[sdc, k])
            k_log, idx, ok = kappa(to_frame(route(log_xy, k), log_xy[k], log_yaw[k]))
            if ok:
                a[1] = np.clip(a[1] + kappa(to_frame(route(log_xy, k), pos, yaw), idx) - k_log, -M.MAX_STEERING, M.MAX_STEERING)
        act = datatypes.Action(data=jnp.zeros((n, 2)).at[sdc].set(jnp.asarray(a)),
                               valid=jnp.zeros((n, 1), dtype=bool).at[sdc].set(True))
        state = env_step(state, act)
    return state


def main():
    packed = M.Packed(VAL_PACKED)
    rng = np.random.default_rng(0)
    res = {p: {"plain": [], "corrected": []} for p in PERTURB}
    for i in range(N):
        index, actions = packed.scenario(i)
        o0 = packed.offsets[i]
        st0 = M.construct_state_from_npz(np.load(os.path.join(VAL_DIR, packed.ids[i] + ".npz"), allow_pickle=True))
        sdc = int(jnp.argmax(st0.object_metadata.is_sdc))
        L = st0.log_trajectory
        log_xy, log_yaw = np.asarray(L.xy[sdc]), np.asarray(L.yaw[sdc])
        speed = np.hypot(np.asarray(L.vel_x[sdc]), np.asarray(L.vel_y[sdc]))
        valid = np.asarray(L.valid[sdc])
        ts = [t for t in range(10, 90 - H) if speed[t] >= MIN_SPEED and valid[t:t + H + 1].all()
              and all(k in index for k in range(t, t + H))]
        if not ts:
            continue
        t = int(rng.choice(ts))
        labels = {k: actions[index[k] - o0].copy() for k in range(t, t + H)}
        env_step = jax.jit(M.make_env(st0).step)
        base = M.branch_state(st0, t)
        for p in PERTURB:
            for mode in ("plain", "corrected"):
                fin = drive(env_step, perturb(base, sdc, t, *p), sdc, t, labels, log_xy, log_yaw, mode == "corrected")
                sim_xy = np.asarray(fin.sim_trajectory.xy[sdc, t:t + H + 1])
                lat = np.array([to_frame(sim_xy[k], log_xy[t + k], log_yaw[t + k])[1] for k in range(H + 1)])
                coll, off = M.failures_per_step(fin, sdc)
                win = slice(t + 1, t + H + 1)
                res[p][mode].append((lat, bool(np.asarray(coll)[win].any()), bool(np.asarray(off)[win].any())))
    print(f"{sum(len(v['plain']) for v in res.values()) // len(PERTURB)} scenarios, H={H} steps")
    print(f"{'perturb (dy m, dth rad)':24s} {'mode':10s} {'|lat| 1s':>8s} {'2s':>6s} {'3s':>6s} "
          f"{'overshoot':>9s} {'coll':>6s} {'off':>6s}")
    for p in PERTURB:
        for mode in ("plain", "corrected"):
            r = res[p][mode]
            lat = np.array([x[0] for x in r])
            sign0 = np.sign(lat[:, 1:3].mean(1, keepdims=True))  # side the car starts on
            over = np.maximum(0, -(lat * sign0)).max(1)
            print(f"{str(p):24s} {mode:10s} {np.median(abs(lat[:, 10])):8.2f} {np.median(abs(lat[:, 20])):6.2f} "
                  f"{np.median(abs(lat[:, 30])):6.2f} {np.median(over):9.2f} "
                  f"{np.mean([x[1] for x in r]):6.1%} {np.mean([x[2] for x in r]):6.1%}")


if __name__ == "__main__":
    main()
