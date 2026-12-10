"""Submit a validation2.py stage with its training runs packed three to a GPU job (jobs/train_pack.sbatch).

Collects the sbatch commands the stage would issue, groups the trainings (BC-type first, CQL last, 3 per
job), submits the packs and then every evaluation with afterany on its pack. Runs listed after --skip (a
training already running) are left alone, with their evaluations.
Usage: python jobs/pack_stage.py STAGE [--submit] [--per N] [--skip RUN ...]
"""
import os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
argv = sys.argv[:]; sys.argv = [a for a in argv if a != "--submit"][:2]
import validation as V, validation2 as W

stage, submit = argv[1], "--submit" in argv
per = int(argv[argv.index("--per") + 1]) if "--per" in argv else 3
skip = set(argv[argv.index("--skip") + 1:]) if "--skip" in argv else set()
cmds = []
def collect(cmd):
    cmds.append(cmd); return f"T{len(cmds) - 1}"
V.sbatch = W.sbatch = collect
train0 = W.train
W.train = lambda name, *a, **k: "SKIP" if name in skip else train0(name, *a, **k)
V.SUBMIT = True
W.main(stage)
trains = [(i, c) for i, c in enumerate(cmds) if "jobs/train.sbatch" in c]
evals = [c for c in cmds if "jobs/eval.sbatch" in c and "afterok:SKIP" not in " ".join(c)]
args_of = lambda c: c[c.index("jobs/train.sbatch") + 1:]
order = [t for t in trains if args_of(t[1])[0] != "bccql"] + [t for t in trains if args_of(t[1])[0] == "bccql"]
bc = [t for t in order if args_of(t[1])[0] != "bccql"]; cq = [t for t in order if args_of(t[1])[0] == "bccql"]
packs = [bc[i:i + per] for i in range(0, len(bc), per)] + [cq[i:i + per] for i in range(0, len(cq), per)]
job_of = {}
os.makedirs("/w/20262/mnonna/logs/packs", exist_ok=True)
for k, pack in enumerate(packs):
    lst = f"/w/20262/mnonna/logs/packs/{stage}_{os.getpid()}_{k}.txt"
    open(lst, "w").write("".join(" ".join(args_of(c)) + "\n" for _, c in pack))
    cmd = ["sbatch", "--parsable", "-J", f"pack_{stage}_{k}", "jobs/train_pack.sbatch", lst]
    jid = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip() if submit else f"P{k}"
    print(jid, [args_of(c)[4] for _, c in pack])
    for i, _ in pack:
        job_of[f"T{i}"] = jid
n = 0
for c in evals:
    c = [("--dependency=afterany:" + job_of[a.split(":")[1]] if a.startswith("--dependency=afterok:T") else a) for a in c]
    if submit:
        subprocess.run(c, check=True, capture_output=True)
    n += 1
print(f"{len(trains)} trainings in {len(packs)} packs, {n} evaluations", "submitted" if submit else "(dry run)")
