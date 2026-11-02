"""Check that the fixed off-road metric fires when it should.

For each scenario, evaluates the upstream (patched) `check_off_road` on the logged SDC
trajectory and on copies shifted sideways (perpendicular to heading). Logged driving should
almost never be off-road; large shifts should almost always be.

Usage: python test_offroad.py --scenario_dir DIR --num 200
"""
import argparse, glob, os, sys
import numpy as np
from jax import numpy as jnp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "WaymoOfflineRL"))
from src.shared.utils import construct_state_from_npz
from src.stage_4_evaluation import metrics as repo_metrics

SHIFTS_M = (0.0, 3.0, -3.0, 6.0, -6.0, 15.0, -15.0)  # + left, - right (towards the curb)


def shifted(state, sdc, d):
    """State whose sim trajectory is the log with the SDC moved d metres to its left."""
    tr = state.log_trajectory
    x = tr.x.at[sdc].add(-d * jnp.sin(tr.yaw[sdc]))
    y = tr.y.at[sdc].add(d * jnp.cos(tr.yaw[sdc]))
    return state.replace(sim_trajectory=tr.replace(x=x, y=y))


def main(args):
    files = sorted(glob.glob(os.path.join(args.scenario_dir, "*.npz")))[: args.num]
    hits = {d: [] for d in SHIFTS_M}
    for f in files:
        state = construct_state_from_npz(np.load(f, allow_pickle=True))
        sdc = int(jnp.argmax(state.object_metadata.is_sdc))
        for d in SHIFTS_M:
            hits[d].append(repo_metrics.check_off_road(shifted(state, sdc, d), sdc))
    print(f"\n=== off-road rate over {len(files)} scenarios (SDC shifted d metres, + left / - right) ===")
    for d in SHIFTS_M:
        print(f"d = {d:+5.1f} m: {100 * np.mean(hits[d]):5.1f}%")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scenario_dir", required=True)
    p.add_argument("--num", type=int, default=200)
    main(p.parse_args())
