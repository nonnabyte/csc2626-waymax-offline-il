"""Bird's-eye pictures of closed-loop rollouts for the report (path-only route, seed 0, test split).

Stage 1 (--mine): pick scenarios by the outcome pattern of three policies in their evaluation JSONs,
re-run the rollouts with evaluate.run_single_rollout (same inputs as the evaluation) and save every
trajectory to OUT/<scenario>.npz. The re-run outcome must equal the JSON's (asserted).
Stage 2 (--sheet): one contact sheet per pattern. Stage 3 (--figure ID ID ID): the report figure.

Usage: python render_rollouts.py --out DIR --mine | --sheet | --figure ID [ID ...]
"""
import argparse, glob, json, os, sys

import numpy as np

SRC = os.path.dirname(os.path.abspath(__file__))
R, E = "/w/20262/mnonna/ckpt/runs", "/w/20262/mnonna/outputs/eval"
POLICIES = [  # label, run, arch, ego history replaced by its mean
    ("BC with ego history (MLP)", "step7_bca_w256d4_spatial_lr1e3_s0", "mlp", False),
    ("BC with both fixes (MLP)", "step7_sbc_drop10_w256d4_normloss_spatial_lr3e4_s0", "mlp", True),
    ("BC with both fixes (Transformer)", "step9_sbc_drop10_w256d4_normloss_tf_spatial_lr3e5_s0", "transformer", True),
]
PATTERNS = {"A": ("offroad", "arrived", "arrived"), "B": ("collided", "collided", "arrived"),
            "C": ("collided", "short", "arrived"), "D": ("collided", "collided", "collided"),
            "E": ("short", "short", "arrived"), "F": ("collided", "arrived", "arrived")}
FIRST = 11  # first simulated step index (after 1 s of history)
BLUE, INK, MUTED, RED = "#257de0", "#191919", "#666666", "#d92d20"


def category(x):
    if x["collided"]:
        return "collided"
    if x["off_road"]:
        return "offroad"
    ok = (x["route_progress"] >= 0.9) if x.get("route_progress") is not None else x["goal_completed"]
    return "arrived" if ok else "short"


def mine(args):
    import jax, torch
    from jax import numpy as jnp
    sys.path.insert(0, os.path.join(SRC, "..", "third_party", "WaymoOfflineRL"))
    from src.shared.utils import construct_state_from_npz, TrainingConfig
    from waymax import config as _config, dynamics, env as _env
    import evaluate as ev, policy, spatial_route
    from mine_negatives import failures_per_step

    res = [{r["scenario_id"]: r for r in json.load(open(os.path.join(E, f"{run}_test_spatial.json")))["per_scenario_results"]}
           for _, run, _, _ in POLICIES]
    config = TrainingConfig()
    models = []
    for _, run, arch, ego_mean in POLICIES:
        stats = torch.load(os.path.join(R, run, "state_stats_structured.pt"), weights_only=True)
        assert stats.get("route_input") == "spatial"
        m = policy.sized_actor(config, 256, 4, arch)
        m.load_state_dict(torch.load(os.path.join(R, run, "model.pth"), map_location="cpu")["actor_state_dict"])
        models.append((m.to(config.device).eval(), stats, ego_mean))
    ev.ROUTE_MODE = "spatial"
    scen_dir = os.path.expanduser("~/WaymoOfflineAgent/data/processed_validation")
    for key, pat in PATTERNS.items():
        ids = sorted(i for i in res[0] if tuple(category(r[i]) for r in res) == pat)
        done = 0
        for sid in ids:
            if done >= args.n:
                break
            data = np.load(os.path.join(scen_dir, sid + ".npz"), allow_pickle=True)
            state = construct_state_from_npz(data)
            sdc = int(jnp.argmax(state.object_metadata.is_sdc))
            log = jax.device_get(state.log_trajectory)
            v = np.asarray(log.valid[sdc])
            lxy = np.stack([log.x[sdc], log.y[sdc]], 1)[v]
            if np.linalg.norm(np.diff(lxy, axis=0), axis=1).sum() < 40:  # skip near-stationary logs
                continue
            env = _env.MultiAgentEnvironment(dynamics_model=dynamics.InvertibleBicycleModel(), config=_config.EnvironmentConfig(
                max_num_objects=state.num_objects, controlled_object=_config.ObjectType.SDC,
                metrics=_config.MetricsConfig(), rewards=_config.LinearCombinationRewardConfig(rewards={})))
            out = {"pattern": key, "sdc": sdc, "log_xy": lxy, "yaw0": float(log.yaw[sdc][v][min(10, v.sum() - 1)])}
            rg = jax.device_get(state.roadgraph_points)
            out.update(rg_x=np.asarray(rg.x), rg_y=np.asarray(rg.y), rg_types=np.asarray(rg.types), rg_valid=np.asarray(rg.valid))
            for k, ((model, stats, ego_mean), r) in enumerate(zip(models, res)):
                dev = config.device
                ev.STATE_STATS = ({a: b.to(dev) for a, b in stats["mean"].items()}, {a: b.to(dev) for a, b in stats["std"].items()})
                ev.EGO_MEAN = stats["mean"]["ego"].cpu().numpy().astype(np.float32) if ego_mean else None
                ev.GOAL_MEAN = stats["mean"]["rules"][:3].cpu().numpy().astype(np.float32)
                final = ev.run_single_rollout(env, state, model, "cql", config, data["map_data"].item())
                col, off = (np.array(a) for a in failures_per_step(final, sdc))
                col[:FIRST] = False; off[:FIRST] = False
                sim = jax.device_get(final.sim_trajectory)
                steps = np.arange(FIRST - 1, v.size)  # as evaluate.driving_metrics: the log from the first simulated step
                lsim = np.stack([log.x[sdc], log.y[sdc]], 1)[steps][v[steps]]
                rp = spatial_route.route_progress(lsim, np.array([sim.x[sdc, -1], sim.y[sdc, -1]]))
                got = "collided" if col.any() else "offroad" if off.any() else "arrived" if rp is not None and rp >= 0.9 else "short"
                assert got == pat[k], f"{sid} policy {k}: re-run {got}, evaluation {pat[k]}"
                out.update({f"p{k}_x": np.asarray(sim.x), f"p{k}_y": np.asarray(sim.y), f"p{k}_yaw": np.asarray(sim.yaw),
                            f"p{k}_valid": np.asarray(sim.valid), f"p{k}_len": np.asarray(sim.length), f"p{k}_wid": np.asarray(sim.width),
                            f"p{k}_col": col, f"p{k}_off": off, f"p{k}_progress": rp})
            np.savez_compressed(os.path.join(args.out, f"{key}_{sid}.npz"), **out)
            done += 1
            print("saved", key, sid, flush=True)


def box(x, y, yaw, l, w):
    c, s = np.cos(yaw), np.sin(yaw)
    pts = np.array([[l / 2, w / 2], [l / 2, -w / 2], [-l / 2, -w / 2], [-l / 2, w / 2]])
    return np.stack([x + pts[:, 0] * c - pts[:, 1] * s, y + pts[:, 0] * s + pts[:, 1] * c], 1)


def draw(ax, d, k, half=None, label=True):
    """One panel: policy k of scenario dict d, rotated so the ego initially drives up the page."""
    sdc = int(d["sdc"])
    a = np.pi / 2 - float(d["yaw0"])
    c, s = np.cos(a), np.sin(a)
    o = d["log_xy"][0]
    rot = lambda x, y: ((x - o[0]) * c - (y - o[1]) * s, (x - o[0]) * s + (y - o[1]) * c)
    X, Y, YAW, V = d[f"p{k}_x"], d[f"p{k}_y"], d[f"p{k}_yaw"], d[f"p{k}_valid"]
    col, off = d[f"p{k}_col"], d[f"p{k}_off"]
    fail = col | off
    T = X.shape[1]
    t_end = int(np.argmax(fail)) if fail.any() else T - 1
    lx, ly = rot(d["log_xy"][:, 0], d["log_xy"][:, 1])
    px, py = rot(X[sdc, FIRST - 1:t_end + 1], Y[sdc, FIRST - 1:t_end + 1])
    # view: the logged path and the three policies' paths, same window for the three panels of a scenario
    ax_, ay_ = [lx], [ly]
    for q in range(3):
        f = d[f"p{q}_col"] | d[f"p{q}_off"]
        te = int(np.argmax(f)) if f.any() else T - 1
        qx, qy = rot(d[f"p{q}_x"][sdc, FIRST - 1:te + 1], d[f"p{q}_y"][sdc, FIRST - 1:te + 1])
        ax_.append(qx); ay_.append(qy)
    ax_, ay_ = np.concatenate(ax_), np.concatenate(ay_)
    if half is None:
        half = max(max(np.ptp(ax_), np.ptp(ay_)) / 2 + 9, 24)
    cx, cy = (ax_.min() + ax_.max()) / 2, (ay_.min() + ay_.max()) / 2
    gx, gy = rot(d["rg_x"], d["rg_y"])
    near = d["rg_valid"] & (np.abs(gx - cx) < half) & (np.abs(gy - cy) < half)
    lane = near & np.isin(d["rg_types"], (1, 2, 3))
    edge = near & np.isin(d["rg_types"], (15, 16))
    ax.scatter(gx[lane], gy[lane], s=0.5, color="#d0d0d0", linewidths=0, zorder=1, rasterized=True)
    ax.scatter(gx[edge], gy[edge], s=2.2, color="#4d4d4d", linewidths=0, zorder=2, rasterized=True)
    for j in np.where(V[:, t_end])[0]:
        if j == sdc:
            continue
        bx, by = rot(X[j, t_end], Y[j, t_end])
        if abs(bx - cx) > half or abs(by - cy) > half:
            continue
        b = box(bx, by, YAW[j, t_end] + a, d[f"p{k}_len"][j, t_end], d[f"p{k}_wid"][j, t_end])
        ax.fill(b[:, 0], b[:, 1], facecolor="#9e9e9e", edgecolor="white", linewidth=0.4, zorder=3)
    ax.plot(lx, ly, color=INK, lw=0.9, ls=(0, (3, 2)), zorder=4)
    ax.plot(px[:1], py[:1], marker="o", ms=3.2, mfc="white", mec=BLUE, mew=1.0, zorder=7)
    ax.plot(px, py, color=BLUE, lw=2.0, solid_capstyle="round", zorder=5)
    ex, ey = rot(X[sdc, t_end], Y[sdc, t_end])
    b = box(ex, ey, YAW[sdc, t_end] + a, d[f"p{k}_len"][sdc, t_end], d[f"p{k}_wid"][sdc, t_end])
    ax.fill(b[:, 0], b[:, 1], facecolor=RED if fail.any() else BLUE, edgecolor=INK, linewidth=0.5, zorder=6)
    if label:
        secs = (t_end - FIRST + 1) / 10
        prog = d[f"p{k}_progress"]
        txt = (f"collision at {secs:.1f} s" if col.any() and (not off.any() or np.argmax(col) <= np.argmax(off)) else
               f"off-road at {secs:.1f} s" if off.any() else
               "arrived" if prog is not None and float(prog) >= 0.9 else f"stops short ({100 * float(prog):.0f}% of path)")
        ax.text(0.04, 0.96, txt, transform=ax.transAxes, ha="left", va="top", fontsize=10,
                color=RED if fail.any() else INK, bbox=dict(facecolor="white", edgecolor="none", pad=1.2, alpha=0.85), zorder=9)
    ax.set_xlim(cx - half, cx + half); ax.set_ylim(cy - half, cy + half)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color("#cccccc"); sp.set_linewidth(0.6)
    return half


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman"],
                         "pdf.fonttype": 42, "legend.frameon": False})
    return plt


def sheet(args):
    plt = setup()
    for key in PATTERNS:
        files = sorted(glob.glob(os.path.join(args.out, f"{key}_*.npz")))
        if not files:
            continue
        fig, axes = plt.subplots(len(files), 3, figsize=(7, 2.35 * len(files)), squeeze=False)
        for i, f in enumerate(files):
            d = np.load(f, allow_pickle=True)
            for k in range(3):
                draw(axes[i, k], d, k)
            axes[i, 0].set_ylabel(os.path.basename(f)[2:-4], fontsize=6)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, f"sheet_{key}.png"), dpi=110)
        plt.close(fig)
        print("wrote sheet", key)


def figure(args):
    plt = setup()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    n = len(args.figure)
    fig, axes = plt.subplots(n, 3, figsize=(7.0, 2.28 * n + 0.42), squeeze=False)
    for i, sid in enumerate(args.figure):
        d = np.load(glob.glob(os.path.join(args.out, f"?_{sid}.npz"))[0], allow_pickle=True)
        for k in range(3):
            draw(axes[i, k], d, k)
            if i == 0:
                axes[i, k].set_title(POLICIES[k][0], fontsize=10.5, pad=4, color=INK)
        axes[i, 0].set_ylabel(f"Scenario {i + 1}", fontsize=10.5, color=INK)
    handles = [Line2D([], [], color=INK, lw=0.8, ls=(0, (3, 2)), label="logged human path"),
               Line2D([], [], color=BLUE, lw=2.0, label="policy's path"),
               Patch(facecolor=BLUE, edgecolor=INK, linewidth=0.5, label="ego after 8 s"), Patch(facecolor=RED, edgecolor=INK, linewidth=0.5, label="ego at the failure"),
               Patch(facecolor="#9e9e9e", label="other agents"), Line2D([], [], color="#4d4d4d", lw=1.2, label="road edge")]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=8.8, handlelength=1.5, columnspacing=1.0, handletextpad=0.5,
               bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.035, right=0.995, top=1 - 0.2 / (2.28 * n + 0.42), bottom=0.34 / (2.28 * n + 0.42), wspace=0.03, hspace=0.04)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out, f"fig_rollouts.{ext}"), dpi=300)
    print("wrote fig_rollouts")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--mine", action="store_true")
    p.add_argument("--sheet", action="store_true")
    p.add_argument("--figure", nargs="+")
    p.add_argument("--n", type=int, default=5, help="scenarios per pattern")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.mine:
        mine(args)
    if args.sheet:
        sheet(args)
    if args.figure:
        figure(args)
