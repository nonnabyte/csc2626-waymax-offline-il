"""Arm 3 hard negatives: load the mined failures (mine_negatives.py) and the hinge loss.

Usable states: the control branch (delta = 0) neither collides nor goes off-road and stays
within max_control_dev m of the logged SDC position. For each usable state and each offset
family (acceleration +, steering -, steering +), the hard negative is the smallest offset of
the family that fails; its action is a*_t + delta, clipped to the label limits, exactly the
first action of that mined branch (dropped if clipping makes it equal a*_t).

Hinge (per negative), along the perturbed action dimension k only and relative to the offset
delta_k = a_neg_k - a*_k:  max(0, m - |pi(s)_k - a_neg_k| / |delta_k|).
It is 0 at the expert action for m <= 1, m at the failing action, and in [0, m] for every
negative whatever its family or offset size. It is symmetric about a_neg_k, so a prediction
beyond a_neg_k (seen from a*_k) within m |delta_k| is pushed further from the expert.
one_sided: max(0, m - (a_neg_k - pi(s)_k) sign(delta_k) / |delta_k|), i.e. pi(s)_k must lie at
least m |delta_k| on the expert's side of a_neg_k; the gradient always points toward a*_k, and
for m <= 1 it is 0 at and beyond the expert action. (A distance over both dimensions would let the
policy's ordinary error in the other dimension hide the small steering negatives.)
"""
import glob, os

import numpy as np
import torch

from mine_negatives import candidate_actions


def families(deltas):
    """Candidate indices per offset family (dimension, sign), each sorted by magnitude."""
    out = []
    for dim in (0, 1):
        for sign in (-1, 1):
            idx = [i for i, d in enumerate(deltas) if np.sign(d[dim]) == sign and d[1 - dim] == 0]
            if idx:
                out.append(sorted(idx, key=lambda i: abs(deltas[i][dim])))
    return out


def load_negatives(path, packed_actions, max_control_dev=1.0):
    """(sample_idx, negative actions, perturbed dimension, family id) of the hard negatives in path/shard_*.npz.
    packed_actions: the packed training actions (the a*_t the miner used)."""
    shards = sorted(glob.glob(os.path.join(path, "shard_*.npz")))
    assert shards, f"no shards in {path}"
    d = [np.load(f) for f in shards]
    deltas = d[0]["deltas"]
    assert all(np.array_equal(x["deltas"], deltas) for x in d) and np.all(deltas[0] == 0)
    get = lambda k: np.concatenate([x[k] for x in d])
    sample_idx, fail, dev = get("sample_idx"), get("collided") | get("offroad"), get("control_dev")
    usable = ~fail[:, 0] & (dev < max_control_dev)
    rows, acts, fam_ids = [], [], []
    for f, idx in enumerate(families(deltas)):
        hit = fail[:, idx] & usable[:, None]
        has = hit.any(1)
        first = np.array(idx)[hit[has].argmax(1)]
        rows.append(sample_idx[has]); fam_ids.append(np.full(has.sum(), f))
        a_star = np.asarray(packed_actions[sample_idx[has]])
        acts.append(np.stack([candidate_actions(a[None])[c, 0] for a, c in zip(a_star, first)]) if has.any()
                    else np.zeros((0, 2), np.float32))
    rows, acts, fam_ids = np.concatenate(rows), np.concatenate(acts).astype(np.float32), np.concatenate(fam_ids)
    fam_dim = np.array([int(deltas[f[0]][1] != 0) for f in families(deltas)])
    dims = fam_dim[fam_ids]
    # an offset can be clipped away at step t when a*_t is at a label limit (the branch still
    # differs later); such a negative's action equals the expert's and carries no signal
    effective = np.abs(acts[np.arange(len(acts)), dims] - np.asarray(packed_actions[rows])[np.arange(len(acts)), dims]) > 1e-6
    rows, acts, dims, fam_ids = rows[effective], acts[effective], dims[effective], fam_ids[effective]
    print(f"negatives: {len(shards)} shards, {len(sample_idx)} states, {usable.sum()} usable "
          f"({usable.mean():.0%}), {len(rows)} hard negatives ({(~effective).sum()} dropped: offset clipped away at t) "
          f"(per family {np.bincount(fam_ids, minlength=len(families(deltas))).tolist()})", flush=True)
    return rows, acts, dims, fam_ids


def hinge_loss(pred, a_neg, a_star, dims, margin, one_sided=False):
    i = torch.arange(len(dims), device=pred.device)
    delta = a_neg[i, dims] - a_star[i, dims]
    if one_sided:
        # distance from a_neg measured toward the expert: past a_neg (away from a*) it is negative
        return torch.relu(margin - (a_neg[i, dims] - pred[i, dims]) * torch.sign(delta) / delta.abs()).mean()
    return torch.relu(margin - (pred[i, dims] - a_neg[i, dims]).abs() / delta.abs()).mean()
