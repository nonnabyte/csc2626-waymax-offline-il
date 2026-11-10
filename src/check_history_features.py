"""Are the ego history features (accel, yaw_rate) the same quantity in training and closed loop?

Data side (packed cql_val): ego accel at t vs the expert accel label at t-1, and ego yaw_rate
at t vs the label steering at t-1 times the distance it acts over, (speed dt + a dt^2 / 2) / dt.
Closed loop (evaluate.py rollouts of a policy, same featurizer and normalization): the same
two relations with the policy's previous action, after the dynamics' clip (|accel| <= 6,
|steering| <= 0.3). Both should hold up to clipping, so the history features mean "my
previous action" in both settings and differ only in whose action it was.

Also reports the feature distributions in both settings.

Usage: python check_history_features.py RUN [N_SCENARIOS]   (RUN = 256x4 run name)
"""
import os, sys

import numpy as np
import jax
from jax import numpy as jnp
import torch

RUN, N = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 30
sys.argv = sys.argv[:1]
import evaluate as E
import policy
from evaluate import ev, FastFeaturizer
from train_fast import PackedData, PACKED
from waymax import datatypes

DT = 0.1


def sim_clip(a):
    return np.array([np.clip(a[0], -6.0, 6.0), np.clip(a[1], -0.3, 0.3)])


def expected(prev_action, prev_speed):
    a, k = sim_clip(prev_action)
    return a, k * (prev_speed * DT + 0.5 * a * DT ** 2) / DT


def report(name, acc_err, yr_err, feats):
    acc_err, yr_err, feats = map(np.asarray, (acc_err, yr_err, feats))
    print(f"{name}: {len(acc_err)} steps; |accel feature - expected| median {np.median(acc_err):.2e} "
          f"p99 {np.quantile(acc_err, .99):.2e}; |yaw_rate - expected| median {np.median(yr_err):.2e} "
          f"p99 {np.quantile(yr_err, .99):.2e}")
    q = np.quantile(feats, [.01, .5, .99], axis=0)
    print(f"   feature quantiles 1/50/99%: accel {q[:, 1].round(2).tolist()}, yaw_rate {q[:, 2].round(3).tolist()}")


def data_side():
    val = PackedData(os.path.join(PACKED, "cql_val"))
    ego, act = val.fields["ego"].numpy(), val.fields["action"].numpy()
    t = val.timestep
    i = np.where(t > 0)[0]
    acc_err, yr_err = [], []
    for j in i:
        a, yr = expected(act[j - 1], ego[j - 1, 0])
        acc_err.append(abs(ego[j, 1] - a)); yr_err.append(abs(ego[j, 2] - yr))
    report("training data (logged)", acc_err, yr_err, ego[i])


def closed_loop():
    d = os.path.join("/w/20262/mnonna/ckpt/runs", RUN)
    config = ev.TrainingConfig()
    stats = torch.load(os.path.join(d, "state_stats_structured.pt"), weights_only=True)
    E.STATE_STATS = ({k: v.to(config.device) for k, v in stats["mean"].items()},
                     {k: v.to(config.device) for k, v in stats["std"].items()})
    model = policy.sized_actor(config, 256, 4)
    model.load_state_dict(torch.load(os.path.join(d, "model.pth"), map_location=config.device)["actor_state_dict"])
    model.to(config.device).eval()
    ids = sorted(open("../splits/val.txt").read().split())[:N]
    acc_err, yr_err, feats = [], [], []
    for sid in ids:
        data = np.load(os.path.join(os.path.expanduser("~/WaymoOfflineAgent/data/processed_validation"), sid + ".npz"), allow_pickle=True)
        init = ev.construct_state_from_npz(data)
        env = ev._env.MultiAgentEnvironment(dynamics_model=ev.dynamics.InvertibleBicycleModel(), config=ev._config.EnvironmentConfig(
            max_num_objects=init.num_objects, controlled_object=ev._config.ObjectType.SDC,
            metrics=ev._config.MetricsConfig(), rewards=ev._config.LinearCombinationRewardConfig(rewards={})))
        state = env.reset(init)
        featurize = FastFeaturizer(state, data["map_data"].item(), config, variant="unified")
        sdc, step = featurize.sdc, jax.jit(env.step)
        prev = None
        for _ in range(int(state.remaining_timesteps)):
            f = featurize(state)
            if prev is not None:
                a, yr = expected(*prev)
                acc_err.append(abs(f["ego"][1] - a)); yr_err.append(abs(f["ego"][2] - yr)); feats.append(f["ego"])
            action = E.policy_action(model, "cql", config, f)
            prev = (action, f["ego"][0])
            n = state.num_objects
            state = step(state, datatypes.Action(data=jnp.zeros((n, 2)).at[sdc].set(action),
                                                 valid=jnp.zeros((n, 1), dtype=bool).at[sdc].set(True)))
    report(f"closed loop ({RUN}, {N} val scenarios)", acc_err, yr_err, feats)


if __name__ == "__main__":
    data_side()
    closed_loop()
