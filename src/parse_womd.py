"""Parse all WOMD scenario shards into per-scenario .npz files (upstream format).

Wraps upstream `process_single_file` so that:
  - the worker count follows the Slurm allocation, not the node's CPU count;
  - each finished shard leaves a marker, so a rerun skips completed shards.

Output: ~/WaymoOfflineAgent/data/processed_{split}/<scenario_id>.npz (what upstream expects).

Usage: python parse_womd.py [--splits training validation] [--workers N]
"""
import argparse, glob, multiprocessing, os, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "WaymoOfflineRL"))
from src.stage_1_parsing.parser_scenarios import process_single_file


def run_shard(task):
    shard, out_dir, done_dir = task
    marker = os.path.join(done_dir, os.path.basename(shard))
    if os.path.exists(marker):
        return shard, "skipped", 0.0
    t0 = time.time()
    process_single_file((shard, out_dir))
    open(marker, "w").close()
    return shard, "done", time.time() - t0


def main(args):
    raw = os.environ["WOMD_RAW"]
    for split in args.splits:
        shards = sorted(glob.glob(os.path.join(raw, split, "*.tfrecord*")))
        out_dir = os.path.expanduser(f"~/WaymoOfflineAgent/data/processed_{split}")
        done_dir = os.path.join(out_dir, ".done")
        os.makedirs(done_dir, exist_ok=True)
        print(f"[{split}] {len(shards)} shards -> {out_dir} with {args.workers} workers", flush=True)
        t0 = time.time()
        with multiprocessing.Pool(args.workers) as pool:
            for i, (shard, status, secs) in enumerate(
                    pool.imap_unordered(run_shard, [(s, out_dir, done_dir) for s in shards]), 1):
                print(f"[{split}] {i}/{len(shards)} {status} {os.path.basename(shard)} {secs:.0f}s", flush=True)
        n_npz = len(glob.glob(os.path.join(out_dir, "*.npz")))
        n_done = len(os.listdir(done_dir))
        print(f"[{split}] finished in {(time.time() - t0) / 60:.1f} min: "
              f"{n_done}/{len(shards)} shards, {n_npz} scenarios", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--splits", nargs="+", default=["validation", "training"])
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    main(p.parse_args())
