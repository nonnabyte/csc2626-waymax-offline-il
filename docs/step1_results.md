# Step 1 — Reproduction of WaymoOfflineRL

Codebase: Guillen-Perez, *From Imitation to Optimization: A Comparative Study of Offline Learning for Autonomous Driving*, arXiv 2508.07029 (not peer reviewed). Code: github.com/AntonioAlgaida/WaymoOfflineRL @ 24706ac, vendored in `third_party/WaymoOfflineRL`. We use it as infrastructure, not as an authority.

## Setup

- **Data:** WOMD v1.1, 432 training shards (~211k scenarios, the size implied by the released training logs: 412 batches × 1024 / 2 samples per scenario).
- **Test / val:** 1,000 test and 2,000 val scenarios drawn from the WOMD validation split (`splits/`, seed 2626, disjoint). The WOMD test split has no future, so it can't be used.
- **Training settings:** taken from the released run logs, not the config defaults.
  - MLP BC (stage 2.8): 500 epochs, lr 1e-4, batch 1024
  - Transformer BC (stage 2.7): 50 epochs, lr 3e-5
  - CQL (stage 3.1): 47 epochs, lr 3e-5, γ 0.95, α 10

  3 seeds each, trained with `src/train_fast.py`. It's the upstream networks, losses and optimizers, with only the data loading changed. It was verified against the upstream trainer on a 20k-scenario subset, in both val loss and closed-loop eval.
- **Evaluation:** `src/evaluate.py` with `jobs/eval.sbatch`, on CPU (GPU rollouts are non-deterministic), all 1,000 test scenarios.
  - "Upstream eval inputs" reproduces upstream `run_evaluation`: the SDC is appended as an agent, and CQL states aren't normalized.
  - The default instead matches the training features.

## Results

`python src/summarize_results.py` builds this table from `results/step1/`. Mean ± 95% t-interval over seeds.
- `success`: goal reached, no collision, no off-road (fixed metric).
- `success_paper`: goal reached, no collision (upstream definition).

| Model | n | success | success_paper | collision | off_road | goal | success_paper per seed |
|---|---|---|---|---|---|---|---|
| Released MLP BC | 1×1000 | 44.8 | 57.5 | 18.9 | 32.8 | 66.9 | 57.5 |
| Released MLP BC (upstream eval inputs) | 1×1000 | 44.6 | 57.0 | 19.4 | 32.7 | 66.9 | 57.0 |
| Released Transformer BC | 1×1000 | 14.6 | 15.1 | 49.7 | 52.7 | 17.1 | 15.1 |
| Retrained MLP BC | 3×1000 | 33.1 ± 19.5 | 40.3 ± 21.4 | 28.0 ± 11.4 | 35.1 ± 5.6 | 46.6 ± 21.8 | 30.4, 46.2, 44.2 |
| Retrained MLP BC (upstream eval inputs) | 3×1000 | 33.0 ± 19.5 | 40.7 ± 21.6 | 27.9 ± 11.1 | 35.2 ± 6.8 | 46.6 ± 23.2 | 30.7, 46.3, 45.1 |
| Retrained Transformer BC | 3×1000 | 17.9 ± 31.3 | 19.1 ± 27.8 | 49.5 ± 29.0 | 48.5 ± 30.3 | 23.6 ± 13.8 | 6.2, 25.5, 25.7 |
| Retrained CQL, epoch 10 | 3×1000 | 20.0 ± 1.8 | 22.8 ± 1.7 | 33.5 ± 6.8 | 32.3 ± 21.5 | 27.0 ± 6.2 | 22.0, 23.2, 23.1 |
| Retrained CQL, epoch 10 (upstream eval inputs) | 3×1000 | 18.4 ± 20.1 | 18.8 ± 20.3 | 39.5 ± 10.7 | 45.8 ± 13.4 | 20.0 ± 20.4 | 10.0, 20.4, 26.1 |
| Retrained CQL, epoch 47 | 3×1000 | 9.3 ± 12.1 | 11.6 ± 12.9 | 48.5 ± 9.8 | 62.7 ± 13.4 | 14.7 ± 12.4 | 7.3, 10.2, 17.4 |
| Retrained CQL, epoch 47 (upstream eval inputs) | 3×1000 | 18.6 ± 21.5 | 18.9 ± 21.2 | 37.5 ± 10.2 | 37.4 ± 5.6 | 19.9 ± 20.6 | 9.1, 24.6, 23.1 |

What the author reported (success / collision / off-road, %):

| Source | MLP BC | Transformer BC | CQL |
|---|---|---|---|
| Paper Table / README | 11.5 / 39.2 / 15.6 | 17.3 / 31.1 / 0.7 | 54.4 / 4.1 / 0.0 |
| Released `outputs/eval_results/*.json` | 55 / 5 / 0 (20 scenarios) | — | 17 / 37 / 0 (100 scenarios, MLP CQL, epoch 10) |

## Gate outcome

| Check | Result |
|---|---|
| Released BC reproduces the author's eval file | ✅ 57.5% vs 55%. Collision agrees on 18 of their 20 scenarios. |
| Retrained BC matches released BC | ⚠️ 40.3 ± 21.4. All 3 seeds are below 57.5. The released "v2" checkpoint is likely a best-of-several or differently trained run. |
| Transformer BC reproduces the paper | ✅ 19.1% retrained, 15.1% released, vs 17.3% reported. |
| CQL reproduces the paper | ❌ against the paper table (54.4%). ✅ against the author's eval file (17%): 22.8% at epoch 10. |
| BC vs CQL ordering | BC > CQL in every seed: worst BC 30.4 > best CQL 26.1. This matches the eval files and **contradicts the paper's headline claim**. |

**Our numbers are the reference from here on.**

## Findings about the codebase / paper

1. **The off-road metric never fired.** Road edges were all typed 14, direction vectors were zero, and the distance logic was wrong. Fixed in `stage_4_evaluation/metrics.py` and `shared/utils.py`, and checked with a lateral-shift test and renders. The real off-road rate is ~33% for the best BC.
2. **Evaluations were tiny:** 20 scenarios for BC, 100 for CQL. At n=20 a 95% CI is roughly ±20 points. The 5% BC collision rate is ~19% on 1,000 scenarios.
3. **The paper table is inconsistent with the released artifacts:**
   - BC 11.5% vs 55–57.5% from the released checkpoint.
   - The CQL row (54.4 / 4.1) resembles the BC eval file (55 / 5).
   - CQL success (54.4) exceeds CQL goal completion (53.2), which the success definition makes impossible.
   - Non-zero off-road rates, which the released metric cannot produce.
   - "CQL (Transformer)", while the released CQL is an MLP.
4. **CQL degrades with training.** Epoch 10 is better than the final epoch 47: 22.8% vs 11.6%, with off-road going from 32% to 63%. The author's eval file used epoch 10. Normalization is applied identically in training and eval, and no feature std is near zero, so this is not an eval bug.
5. **Evaluation on GPU is non-deterministic.** cuBLAS reduction order changes between runs and closed loop amplifies it. CPU eval is bit-identical.
6. **Train/eval input mismatches in upstream eval:**
   - The SDC is appended as an agent at eval but not in training. Negligible effect on BC (≤0.5 pt).
   - CQL is evaluated on unnormalized states, which makes results erratic across seeds.
   - The 2.7 Transformer eval drops the SDC, which its training data includes.
7. **The Transformer BC never sees route, goal or traffic lights** (stage 2.6 features; rules are hard-coded). Its failure is confounded with missing inputs, not just architecture or compounding error.
8. **The real hyperparameters differ from the config defaults and the paper text** (e.g. `num_epochs = 5000` in the config). Training data was ~211k scenarios.
9. The README's stage 3.1 preprocess script doesn't exist; `stage_3_offline_rl/preprocess.py` writes the right format.
10. **Two caveats for any conclusion drawn from this setup:**
    - Route features come from the logged future, i.e. privileged information.
    - Other agents replay their logs (non-reactive).
11. **Seed variance is large with 3 seeds:** BC 30–46%, Transformer 6–26%. This supports 5 seeds per arm.
