# csc2626-waymax-offline-il

CSC2626 (Imitation Learning for Robotics, UofT) final project: a controlled comparison of
behaviour cloning and offline-RL-style fixes for closed-loop driving in Waymax.

Arms: reproduced BC, strong BC, BC + hard negatives, BC + CQL, reward-weighted BC.
Same policy capacity, equal per-arm tuning budget, 5 seeds, 1,000 test scenarios.
See [docs/PLAN.md](docs/PLAN.md).

## Layout

| Path | What |
|---|---|
| `src/` | Our code (new methods, evaluation, sanity checks) |
| `third_party/WaymoOfflineRL/` | Baseline pipeline from Guillen-Perez, "From Imitation to Optimization" (MIT), imported at upstream `24706ac`; our changes are separate commits on top |
| `jobs/` | Slurm sbatch scripts |
| `notebooks/` | Data exploration |
| `env/` | `env.sh` and the pinned `requirements.lock` |
| `docs/` | Plan and report material |

## Setup (UofT CS cluster)

Everything large lives outside git:

| What | Where |
|---|---|
| Python env (uv, Python 3.10) | `/w/20262/mnonna/env/ml` |
| WOMD v1.1 scenario tfrecords | `/w/20262/mnonna/data/womd/v1_1_0` (training -> `/w/158/mnonna`) |
| Parsed `.npz` data | `/w/158/mnonna/worl_data` |
| Upstream checkpoints | `/w/20262/mnonna/ckpt/pretrained` |
| Outputs / logs | `/w/20262/mnonna/outputs`, `/w/20262/mnonna/logs` |

The upstream code reads and writes under `~/WaymoOfflineAgent/{data,models,outputs,runs}`;
those are symlinks to the locations above.

```bash
source /w/20262/mnonna/env.sh      # activates env/ml, sets WOMD_RAW etc.
sbatch jobs/smoke_test.sbatch      # parse one shard + evaluate released MLP BC
sbatch jobs/sanity_expert.sbatch   # replay the logged expert through env + metrics
```

Rebuild the env from `env/requirements.lock`. Waymax must stay pinned to `48b33d7`
(later commits remove `MultiAgentEnvironment`).

## Known issues in the upstream pipeline

- Off-road metric never fires: `construct_state_from_npz` labels road edges type 14,
  `check_off_road` only looks for types 15/16.
- Evaluation re-jits per scenario (~22 s/scenario).
