"""Print TensorBoard scalars of two runs side by side (upstream trainer vs train_fast.py).

Usage: python compare_runs.py RUN_DIR_A RUN_DIR_B TAG [TAG ...] [--every N]
"""
import argparse, glob, os
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def scalars(run_dir):
    files = glob.glob(os.path.join(run_dir, "**", "events.out.tfevents.*"), recursive=True)
    ea = EventAccumulator(os.path.dirname(files[0]), size_guidance={"scalars": 0})
    ea.Reload()
    return {t: {e.step: e.value for e in ea.Scalars(t)} for t in ea.Tags()["scalars"]}


def main(args):
    a, b = scalars(args.a), scalars(args.b)
    for tag in args.tags:
        sa, sb = a.get(tag, {}), b.get(tag, {})
        steps = sorted(set(sa) | set(sb))[:: args.every]
        print(f"\n{tag}   (A={os.path.basename(args.a)}, B={os.path.basename(args.b)})")
        for s in steps:
            fa, fb = sa.get(s), sb.get(s)
            print(f"  step {s:6d}  A {fa if fa is None else round(fa, 5)!s:>10}  B {fb if fb is None else round(fb, 5)!s:>10}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("a"); p.add_argument("b"); p.add_argument("tags", nargs="+")
    p.add_argument("--every", type=int, default=1)
    main(p.parse_args())
