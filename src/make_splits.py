"""Fixed evaluation splits drawn from the parsed WOMD validation scenarios.

WOMD's own test split has no future trajectories, so it cannot be replayed closed-loop.
We therefore carve two disjoint sets out of the 44,097 validation scenarios:
  test (1,000): final numbers only; never used for training or model selection.
  val  (2,000): validation loss, checkpoint selection and hyperparameter sweeps.
  test2 (1,000): second held-out set, drawn after all experiments were fixed (the next 1,000 of the
               same permutation, so test and val are unchanged); confirmation numbers only.
Training uses the WOMD training split only.

Writes splits/test.txt and splits/val.txt (sorted scenario ids). Run once; the lists are
committed, so the seed below only documents how they were made.

Usage: python make_splits.py
"""
import glob, os
import numpy as np

SEED = 2626
SIZES = {"test": 1000, "val": 2000, "test2": 1000}

src = os.path.expanduser("~/WaymoOfflineAgent/data/processed_validation")
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "splits")
ids = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(src, "*.npz")))
assert len(ids) == 44097, f"expected 44,097 parsed validation scenarios, found {len(ids)}"

perm = np.random.default_rng(SEED).permutation(len(ids))
os.makedirs(out, exist_ok=True)
start = 0
for name, n in SIZES.items():
    chosen = sorted(ids[i] for i in perm[start:start + n])
    start += n
    with open(os.path.join(out, f"{name}.txt"), "w") as f:
        f.write("\n".join(chosen) + "\n")
    print(f"{name}: {len(chosen)} scenarios -> splits/{name}.txt")
