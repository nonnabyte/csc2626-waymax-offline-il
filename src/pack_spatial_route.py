"""Write route_spatial.bin (spatial_route.py) next to a packed cql split, in packed sample order.

For each scenario in scenario_ids.txt the raw .npz is loaded and, for timesteps 0..89, the route is
built at the logged SDC pose (position and heading = all_trajectories[sdc][ts, 0:2] and [ts, 6], as
the upstream preprocessing used). Alignment check: the original 'route' field is recomputed from the
same .npz with the upstream formula and must match route.bin (else the job aborts).

--stats_out DIR (train split): DIR/state_stats_structured.pt = --stats_in with mean/std of 'route'
replaced by those of the new field (sample std, floored at 1e-6, as upstream) and the key
route_input='spatial'; DIR/action_weights_stage_2_6.pt copied unchanged.

Usage: python pack_spatial_route.py --split {train,val} [--stats_out DIR]
"""
import argparse, json, multiprocessing, os, shutil, sys, time

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "third_party", "WaymoOfflineRL"))
from src.shared.utils import TrainingConfig
import spatial_route as sr

PACKED = os.path.expanduser("~/WaymoOfflineAgent/data/packed")
N_STEPS = 90


def rot(h):
    c, s = np.cos(h), np.sin(h)
    return np.array([[c, s], [-s, c]])


def one(task):
    sid, npz_dir = task
    d = np.load(os.path.join(npz_dir, sid + ".npz"), allow_pickle=True)
    traj = d["all_trajectories"][int(d["sdc_track_index"])]
    pos, yaw, valid = traj[:, :2].astype(np.float64), traj[:, 6].astype(np.float64), traj[:, 9] > 0
    path, end_yaw = sr.logged_path(pos, valid, yaw)
    new = np.zeros((N_STEPS, len(sr.DISTANCES), 2), np.float32)
    old = np.zeros((N_STEPS, 10, 2), np.float32)
    for ts in range(N_STEPS):
        r = rot(yaw[ts])
        new[ts] = sr.route_points(path, end_yaw, pos[ts], r)
        fut = pos[np.clip(np.arange(ts + 5, ts + 51, 5), 0, 90)]
        old[ts] = (r @ (fut - pos[ts]).T).T
    return sid, new, old


def main(a):
    cfg = TrainingConfig()
    pack = os.path.join(PACKED, f"cql_{a.split}")
    npz_dir = cfg.train_data_dir if a.split == "train" else cfg.val_data_dir
    meta = json.load(open(os.path.join(pack, "meta.json")))
    ids = open(os.path.join(pack, "scenario_ids.txt")).read().split()
    offsets = np.load(os.path.join(pack, "offsets.npy"))
    ts_all = np.fromfile(os.path.join(pack, "timestep.bin"), np.int16)
    n = meta["n_samples"]
    assert len(ids) == meta["n_scenarios"] and offsets[-1] == n and (np.diff(offsets) == N_STEPS).all()
    assert (ts_all.reshape(-1, N_STEPS) == np.arange(N_STEPS)).all()
    route_old = np.memmap(os.path.join(pack, "route.bin"), np.float32, "r", shape=(n, 10, 2))
    out_path = os.path.join(pack, "route_spatial.bin")
    assert not os.path.exists(out_path), f"{out_path} exists"
    tmp = out_path + ".partial"
    s1 = np.zeros((len(sr.DISTANCES), 2)); s2 = np.zeros_like(s1); max_diff, t0 = 0.0, time.time()
    print(f"{a.split}: {len(ids)} scenarios, {n} samples, {a.workers} workers", flush=True)
    with open(tmp, "wb") as f, multiprocessing.Pool(a.workers) as pool:
        for i, (sid, new, old) in enumerate(pool.imap(one, [(s, npz_dir) for s in ids], chunksize=16)):
            assert sid == ids[i]
            o = offsets[i]
            max_diff = max(max_diff, float(np.abs(old - route_old[o:o + N_STEPS]).max()))
            if max_diff > 1e-3:
                raise SystemExit(f"ALIGNMENT FAIL at scenario {i} {sid}: old route differs by {max_diff}")
            f.write(np.ascontiguousarray(new).tobytes())
            s1 += new.astype(np.float64).sum(0); s2 += (new.astype(np.float64) ** 2).sum(0)
            if (i + 1) % 20000 == 0:
                print(f"  {i + 1}/{len(ids)} ({(time.time() - t0) / 60:.1f} min), old-route max diff {max_diff:.2e}", flush=True)
    os.rename(tmp, out_path)
    mean = s1 / n
    std = np.sqrt(np.maximum(s2 - n * mean ** 2, 0) / (n - 1))
    std[std < 1e-6] = 1e-6
    print(f"done in {(time.time() - t0) / 60:.1f} min; old-route max diff {max_diff:.2e}", flush=True)
    print("route_spatial mean\n", mean.round(2), "\nstd\n", std.round(2), flush=True)
    if a.stats_out:
        assert a.split == "train", "--stats_out: train split only"
        os.makedirs(a.stats_out, exist_ok=False)
        stats = torch.load(os.path.join(a.stats_in, "state_stats_structured.pt"), weights_only=True)
        assert "route_input" not in stats
        stats["mean"]["route"] = torch.from_numpy(mean).float()
        stats["std"]["route"] = torch.from_numpy(std).float()
        stats["route_input"] = "spatial"
        torch.save(stats, os.path.join(a.stats_out, "state_stats_structured.pt"))
        shutil.copy(os.path.join(a.stats_in, "action_weights_stage_2_6.pt"), a.stats_out)
        print(f"stats written to {a.stats_out}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", required=True, choices=["train", "val"])
    p.add_argument("--stats_in", default="/w/20262/mnonna/ckpt/derived")
    p.add_argument("--stats_out", default=None)
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    main(p.parse_args())
