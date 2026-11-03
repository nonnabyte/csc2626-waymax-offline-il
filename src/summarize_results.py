"""Step 1 results table: per-group mean and 95% CI over seeds, from evaluate.py output JSONs.

Rates are recomputed from per-scenario results so both success definitions are reported:
  success        goal reached, no collision, no off-road (with the fixed off-road metric)
  success_paper  goal reached, no collision (upstream is_success; off-road never fired upstream)
CI is a t-interval over seeds (each seed evaluated on the same 1,000 test scenarios).

Usage: python summarize_results.py [--dir ../results/step1]
"""
import argparse
import json
import os

import numpy as np
from scipy import stats

GROUPS = {
    "Released MLP BC": ["released_mlp_bc_v2_test_trainfeat.json"],
    "Released MLP BC (upstream eval inputs)": ["released_mlp_bc_v2_test_upstreamfeat.json"],
    "Released Transformer BC": ["released_transformer_bc_test.json"],
    "Retrained MLP BC": [f"step1_bcs_s{s}_test_trainfeat.json" for s in range(3)],
    "Retrained MLP BC (upstream eval inputs)": [f"step1_bcs_s{s}_test_upstreamfeat.json" for s in range(3)],
    "Retrained Transformer BC": [f"step1_bct_s{s}_test.json" for s in range(3)],
    "Retrained CQL, epoch 10": [f"step1_cql_s{s}_e10_test_trainfeat.json" for s in range(3)],
    "Retrained CQL, epoch 10 (upstream eval inputs)": [f"step1_cql_s{s}_e10_test_upstreamfeat.json" for s in range(3)],
    "Retrained CQL, epoch 47": [f"step1_cql_s{s}_e47_test_trainfeat.json" for s in range(3)],
    "Retrained CQL, epoch 47 (upstream eval inputs)": [f"step1_cql_s{s}_e47_test_upstreamfeat.json" for s in range(3)],
}
METRICS = ["success", "success_paper", "collision", "off_road", "goal"]


def rates(path):
    r = json.load(open(path))["per_scenario_results"]
    c, o, g = (np.array([x[k] for x in r]) for k in ("collided", "off_road", "goal_completed"))
    return 100 * np.array([(g & ~c & ~o).mean(), (g & ~c).mean(), c.mean(), o.mean(), g.mean()]), len(r)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default=os.path.join(os.path.dirname(__file__), "..", "results", "step1"))
    args = parser.parse_args()
    print("| Model | n | " + " | ".join(METRICS) + " | success_paper per seed |")
    print("|---" * (len(METRICS) + 3) + "|")
    for name, files in GROUPS.items():
        out = [rates(os.path.join(args.dir, f)) for f in files]
        R = np.array([r for r, _ in out])
        m = R.mean(0)
        if len(files) > 1:
            h = stats.t.ppf(0.975, len(files) - 1) * R.std(0, ddof=1) / np.sqrt(len(files))
            cells = [f"{a:.1f} ± {b:.1f}" for a, b in zip(m, h)]
        else:
            cells = [f"{a:.1f}" for a in m]
        seeds = ", ".join(f"{x:.1f}" for x in R[:, 1])
        print(f"| {name} | {len(files)}×{out[0][1]} | " + " | ".join(cells) + f" | {seeds} |")


if __name__ == "__main__":
    main()
