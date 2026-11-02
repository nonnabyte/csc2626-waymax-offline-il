"""Pack per-scenario preprocessed .pt files into flat arrays for fast training.

Upstream training unpickles every scenario file every epoch (~55 GB over NFS at ~211k
scenarios) to sample a few timesteps from each; that is I/O-bound at ~10 min/epoch. This
packs one format/split once into contiguous float32 arrays (one raw .bin per field plus
meta.json with shapes), so training can hold everything in RAM and sample by indexing.

Per sample: every state field, `action`, `timestep`, and for the cql format `reward` =
upstream stage_3_1 compute_reward(state) (what its dataset computes on the fly).
`offsets` (n_scenarios + 1) delimits each scenario's samples, in the upstream file order.

Usage: python pack_data.py --format {cql,bcs} --split {train,val} [--ids FILE] [--out DIR]
"""
import argparse, glob, json, multiprocessing, os, sys, time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "WaymoOfflineRL"))
from src.shared.utils import TrainingConfig
from src.stage_3_1_structured_mlp_cql.reward_function import compute_reward

DIRS = {("cql", "train"): "cql_preprocess_dir", ("cql", "val"): "cql_preprocess_val_dir",
        ("bcs", "train"): "bcs_preprocess_train_dir", ("bcs", "val"): "bcs_preprocess_val_dir"}
PACKED_ROOT = os.path.expanduser("~/WaymoOfflineAgent/data/packed")


def load_scenario(task):
    path, with_reward = task
    samples = torch.load(path, weights_only=False)
    out = {k: np.stack([np.asarray(s["state"][k], np.float32) for s in samples]) for k in samples[0]["state"]}
    out["action"] = np.stack([np.asarray(s["action"], np.float32) for s in samples])
    out["timestep"] = np.array([s["timestep"] for s in samples], np.int16)
    if with_reward:
        out["reward"] = np.array([compute_reward(s["state"]) for s in samples], np.float32)
    return os.path.basename(path)[:-3], out


def main(args):
    src = getattr(TrainingConfig(), DIRS[(args.format, args.split)])
    out = args.out or os.path.join(PACKED_ROOT, f"{args.format}_{args.split}")
    paths = sorted(glob.glob(os.path.join(src, "*.pt")))
    if args.ids:
        keep = set(open(args.ids).read().split())
        paths = [p for p in paths if os.path.basename(p)[:-3] in keep]
    os.makedirs(out, exist_ok=False)
    print(f"packing {len(paths)} scenarios from {src} -> {out} ({args.workers} workers)", flush=True)

    files, shapes, offsets, ids, t0 = {}, {}, [0], [], time.time()
    tasks = [(p, args.format == "cql") for p in paths]
    with multiprocessing.Pool(args.workers) as pool:
        for i, (sid, arrays) in enumerate(pool.imap(load_scenario, tasks, chunksize=32), 1):
            for k, a in arrays.items():
                if k not in files:
                    files[k] = open(os.path.join(out, f"{k}.bin"), "wb")
                    shapes[k] = (list(a.shape[1:]), str(a.dtype))
                files[k].write(np.ascontiguousarray(a).tobytes())
            offsets.append(offsets[-1] + len(arrays["action"]))
            ids.append(sid)
            if i % 20000 == 0:
                print(f"  {i}/{len(paths)} scenarios ({(time.time() - t0) / 60:.1f} min)", flush=True)
    for f in files.values():
        f.close()
    np.save(os.path.join(out, "offsets.npy"), np.array(offsets, np.int64))
    with open(os.path.join(out, "scenario_ids.txt"), "w") as f:
        f.write("\n".join(ids) + "\n")
    meta = {"n_samples": offsets[-1], "n_scenarios": len(ids), "source": src,
            "fields": {k: {"shape": s, "dtype": d} for k, (s, d) in shapes.items()}}
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"done: {meta['n_scenarios']} scenarios, {meta['n_samples']} samples, "
          f"fields {sorted(meta['fields'])}, {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--format", required=True, choices=["cql", "bcs"])
    p.add_argument("--split", required=True, choices=["train", "val"])
    p.add_argument("--ids", default=None, help="only pack these scenario ids (one per line)")
    p.add_argument("--out", default=None, help=f"default {PACKED_ROOT}/FORMAT_SPLIT")
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    main(p.parse_args())
