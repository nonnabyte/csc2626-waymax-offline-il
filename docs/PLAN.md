# CSC2626 Final Project — Working Plan

Project: the original proposal (`proposal_project_csc2626.pdf`), a controlled re-examination of offline RL and hard negatives vs. strong BC in Waymax, with the TA feedback applied. The diffusion + failure-critic idea is future work only (`future_work_section.tex`).

Key dates: presentation **Dec 8**, final report **Dec 10**.

## Feedback → concrete rules for every run

| Feedback | Rule |
|---|---|
| Policy class fixed *and* large enough | One policy for all arms: the stage 3.1 CQL Actor (`src/policy.py`) on the MLP BC / CQL inputs (route, goal, rules), normalized states. The Transformer's stage 2.6 inputs lack route and goal (Step 1). Before tuning, run a capacity check on BC and CQL: width 256/512 × depth 2/4, 3 seeds, val only. Pick the size where the larger model no longer helps on the validation set. |
| Tune each method fairly | Same sweep budget per arm (e.g. 6 configs). Each arm sweeps its own LR plus its key knob: CQL α, hinge margin m and β, RWBC temperature τ. Select on a **validation split** that is separate from the 1,000 test scenarios. |
| More than 3 seeds | **5 seeds** per arm at the chosen config. |
| Enough eval rollouts | Every seed is evaluated on all **1,000** test scenarios. Hard-scenario subset = 200. |

## Steps

### Step 0 — Cluster and environment setup (Nov 1–2)
- [x] Set up a Python 3.10/3.11 env on `/w/20262/mnonna` (system Python is 3.14, too new for JAX/Waymax).
- [x] Install Waymax and V-Max (JAX) plus PyTorch. Clone WaymoOfflineRL.
- [x] Get WOMD access (register at waymo.com/open), install `gcloud`, download the scenario-format training and validation shards to `/w/20262/mnonna/womd`.
- [x] Smoke test: one `sbatch` job on `gpunodes` that loads a scenario and steps Waymax on the GPU.

### Step 1 — Reproduction gate (Nov 2–7)
- [x] Preprocess WOMD with the WaymoOfflineRL pipeline.
- [x] Retrain the published Transformer BC (Arm 1) and CQL. Build an eval harness that reports all metrics on 1,000 scenarios.
- [x] Validate the off-road metric (drivable side, not just distance to the road edge).
- [x] **Gate:** compare with the published numbers (BC 17.3% / 31.1% collision, CQL 54.4% / 4.1%). If they don't match, our numbers become the reference and the gap becomes a finding.
  - **Outcome:** Transformer BC and the author's eval files reproduce; the paper table's CQL 54.4% does not (retrained CQL 22.8%, BC 40.3%, BC > CQL in every seed). Our numbers are the reference. Results and findings: [step1_results.md](step1_results.md).

### Step 2 — Capacity check and strong BC (Nov 8–12)
- [ ] Capacity check (see the rules table) and freeze the architecture.
- [ ] Arm 2: strong BC (state dropout on ego history, ego-pose perturbation). Run its sweep.
- [ ] Write the per-arm sweep configs and the selection script.

### Step 3 — Remaining arms, tuned (Nov 12–19)
- [ ] Arm 3: hard negatives (perturb expert, execute in Waymax, keep failures). Sweep m and β.
- [ ] Arm 4: strong BC + CQL. Sweep α and LR.
- [ ] Arm 5: RWBC. Check that the weights vary across the data first; drop the arm if they're flat.

### Step 4 — Final runs (Nov 19–26)
- [ ] 5 arms × 5 seeds at the chosen configs, each evaluated on 1,000 test scenarios.
- [ ] *Stretch, only if Step 4 is on track by Nov 22:* self-mined negatives arm.

### Step 5 — Analysis (Nov 26–Dec 2)
- [ ] Bootstrap 95% CIs, McNemar and paired bootstrap tests, Holm correction.
- [ ] Failure taxonomy (collision / off-road / freeze / deadlock) and hard-scenario subset.
- [ ] H1–H3 write-up with figures.

### Step 6 — Slides and report (Dec 3–10)
- [ ] Slides by Dec 7, presentation Dec 8, report Dec 10 (with the future-work section).

## Compute budget (rough)
- Sweeps: 5 arms × ~6 configs × 1 seed ≈ 30 runs
- Final: 5 arms × 5 seeds = 25 runs, plus the capacity check (~4) and the reproduction (~2)
- About 60 training runs. At ≤18 GPU-h each that's ≤1,100 GPU-h. With ~4–6 concurrent GPUs that's 8–11 days of wall-clock time, so start sweeps early and shorten them (fewer steps) where possible.

---

## Cluster how-to (UofT CS)

**Machines**
- `ssh mnonna@cs.toronto.edu` lands on `apps0`: a login box with no GPU and no Slurm. Don't use it for jobs.
- Use **`comps0`–`comps3.cs.toronto.edu`**. These have Slurm (`sbatch`, `srun`, `squeue`, `slurm_report`). Your SSH key already works there.

**GPU partition `gpunodes`** (one GPU per node, 5-day max, 12 h default, up to 64 simultaneous jobs)

| GPU | VRAM | Nodes |
|---|---|---|
| RTX A6000 | 48 GB | 2 |
| RTX 4090 | 24 GB | 5 |
| RTX A4500 | 20 GB | 15 (usually busy) |
| RTX A4000 | 16 GB | 2 |
| RTX A2000 | 6–12 GB | 2 |

Request a type with `--gres=gpu:rtx_4090:1`, or use `--gres=gpu:1` for any GPU (shorter queue). The A4500 nodes have only 4 CPUs / 29 GB RAM, so data loading may bottleneck there.

**Storage**
- `/u/mnonna`: home, small files and code.
- `/w/20262/mnonna`: 1.4 TB free. Put the env, the WOMD data, checkpoints and logs here.
- Node `/tmp` is RAM-backed, so don't write big files to it.

**Job template** (`train.sbatch`)
```bash
#!/bin/bash
#SBATCH -p gpunodes
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 18:00:00
#SBATCH -o /w/20262/mnonna/logs/%x_%j.out
#SBATCH -J bc_seed0

source /w/20262/mnonna/env/bin/activate
cd /u/mnonna/csc2626
python train.py --arm bc --seed 0
```
Submit from `comps0`: `sbatch train.sbatch`. Check with `squeue -u mnonna` or `slurm_report`. For an interactive GPU shell, use `srun -p gpunodes --gres=gpu:1 -c 4 --mem=16G -t 2:00:00 --pty bash`.
