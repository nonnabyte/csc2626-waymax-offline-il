"""Checks for negatives.py.

1. families(DELTAS): acceleration +, steering -, steering +, each by increasing magnitude.
2. load_negatives on a mined directory, re-derived independently from the raw shard arrays:
   every negative comes from a usable state (control clean, drift < max), its action is the
   expert action plus a failing offset (after clipping), and no smaller offset of the same
   family failed; every usable state with a failing family yields exactly one negative, unless the
   offset is clipped away at t.
3. hinge_loss: zero at the expert action for m <= 1, exactly m at the negative, only the
   perturbed dimension gets a gradient, and a gradient step moves away from the negative.
4. one-sided hinge: same values on the expert's side of the negative; beyond the negative it
   is larger, and its gradient step always moves toward the expert (the two-sided one moves
   away from the expert there); 0 anywhere from the m-point through and beyond the expert.

Usage: python test_negatives.py MINED_DIR
"""
import glob, json, os, sys

import numpy as np
import torch

import mine_negatives as M
import negatives as N

MINED = sys.argv[1]


def test_families():
    fam = N.families(M.DELTAS)
    got = [[tuple(M.DELTAS[i]) for i in f] for f in fam]
    want = [[(1.0, 0.0), (2.0, 0.0), (4.0, 0.0)],
            [(0.0, -0.01), (0.0, -0.02), (0.0, -0.04), (0.0, -0.08)],
            [(0.0, 0.01), (0.0, 0.02), (0.0, 0.04), (0.0, 0.08)]]
    assert [[tuple(np.round(x, 6)) for x in f] for f in got] == want, got
    print("families: OK")


def test_load():
    packed = M.Packed()
    idx, acts, dims, fam = N.load_negatives(MINED, packed.action, max_control_dev=1.0)
    raw = [np.load(f) for f in sorted(glob.glob(os.path.join(MINED, "shard_*.npz")))]
    cat = lambda k: np.concatenate([r[k] for r in raw])
    s_idx, fail, dev = cat("sample_idx"), cat("collided") | cat("offroad"), cat("control_dev")
    row = {s: i for i, s in enumerate(s_idx)}
    fams = N.families(M.DELTAS)
    seen = set()
    for s, a, f, k in zip(idx, acts, fam, dims):
        r = row[s]
        assert not fail[r, 0] and dev[r] < 1.0
        a_star = np.asarray(packed.action[s])
        cands = M.candidate_actions(a_star[None])[:, 0]
        hits = [c for c in fams[f] if np.allclose(cands[c], a)]
        assert hits and fail[r, hits[0]], (s, a)
        assert M.DELTAS[hits[0]][k] != 0 and M.DELTAS[hits[0]][1 - k] == 0
        assert not any(fail[r, c] for c in fams[f][: fams[f].index(hits[0])]), "a smaller offset also failed"
        seen.add((s, f))
    def first_differs(r, ids):
        c = ids[int(np.argmax(fail[r, ids]))]
        k = int(M.DELTAS[c][1] != 0)
        a_star = np.asarray(packed.action[s_idx[r]])
        return abs(M.candidate_actions(a_star[None])[c, 0, k] - a_star[k]) > 1e-6
    expected = {(s_idx[r], f) for r in range(len(s_idx)) if not fail[r, 0] and dev[r] < 1.0
                for f, ids in enumerate(fams) if fail[r, ids].any() and first_differs(r, ids)}
    assert seen == expected and len(seen) == len(idx)
    print(f"load_negatives: OK ({len(idx)} negatives re-derived from the raw shards)")


def test_hinge():
    torch.manual_seed(0)
    a_star = torch.randn(64, 2) * torch.tensor([2.0, 0.05])
    dims = torch.randint(0, 2, (64,))
    i = torch.arange(64)
    delta = torch.zeros(64, 2)
    delta[i, dims] = torch.where(dims == 0, 1.0, 0.01) * torch.sign(torch.randn(64))
    a_neg = a_star + delta
    for m in (0.5, 1.0):
        assert N.hinge_loss(a_star, a_neg, a_star, dims, m).item() < 1e-5
    assert abs(N.hinge_loss(a_neg, a_neg, a_star, dims, 1.5).item() - 1.5) < 1e-5
    pred = (a_star + 0.3 * delta).requires_grad_()  # 30% of the way toward the negative
    loss = N.hinge_loss(pred, a_neg, a_star, dims, 1.0)
    assert abs(loss.item() - 0.3) < 1e-4
    loss.backward()
    assert (pred.grad[i, 1 - dims] == 0).all()
    moved = pred.detach() - 1e-4 * pred.grad
    assert ((moved - a_neg)[i, dims].abs() > (pred.detach() - a_neg)[i, dims].abs()).all()
    print("hinge: OK")


def test_hinge_one_sided():
    torch.manual_seed(0)
    a_star = torch.randn(64, 2) * torch.tensor([2.0, 0.05])
    dims = torch.randint(0, 2, (64,))
    i = torch.arange(64)
    delta = torch.zeros(64, 2)
    delta[i, dims] = torch.where(dims == 0, 1.0, 0.01) * torch.sign(torch.randn(64))
    a_neg = a_star + delta
    for frac in (0.3, 0.6, 0.9):  # between expert and negative: identical to the two-sided hinge
        pred = a_star + frac * delta
        assert torch.allclose(N.hinge_loss(pred, a_neg, a_star, dims, 1.0, one_sided=True),
                              N.hinge_loss(pred, a_neg, a_star, dims, 1.0), atol=1e-5)
    for frac in (0.0, -0.5, -3.0):  # at / beyond the expert, m = 0.5: no loss
        assert N.hinge_loss(a_star + frac * delta, a_neg, a_star, dims, 0.5, one_sided=True).item() < 1e-5
    pred = (a_star + 1.2 * delta).requires_grad_()  # beyond the negative
    one = N.hinge_loss(pred, a_neg, a_star, dims, 0.5, one_sided=True)
    assert abs(one.item() - 0.7) < 1e-4, one.item()  # m + 0.2
    one.backward()
    toward = lambda p: (p - a_star)[i, dims].abs()
    assert (toward(pred.detach() - 1e-4 * pred.grad) < toward(pred.detach())).all()
    pred2 = (a_star + 1.2 * delta).requires_grad_()
    N.hinge_loss(pred2, a_neg, a_star, dims, 0.5).backward()
    assert (toward(pred2.detach() - 1e-4 * pred2.grad) > toward(pred2.detach())).all()  # the flaw
    print("one-sided hinge: OK (two-sided pushes away from the expert beyond the negative; one-sided toward)")


if __name__ == "__main__":
    test_families()
    test_hinge()
    test_hinge_one_sided()
    test_load()
