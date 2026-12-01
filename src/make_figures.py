"""Figures for the report and poster, from the eval JSONs (test split, 5 seeds unless noted).

  fig_main       test success per method: bars from 0 + zoomed seed dots, expert / route-follower lines
  fig_route      success with the oracle route, without it, and without route and goal
  fig_traffic    success under log-replay, capped-IDM and IDM traffic
  fig_weights    the action-rarity loss weights (accel x steer) and their distribution over training samples
  fig_quality    jerk and failure modes per method
  fig_stability  per-seed success of the two weighted-loss BC variants, best-val vs last checkpoint
Also writes figure_data.json (every plotted number). Usage: python make_figures.py [OUT_DIR]
"""
import json, os, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

D = "/w/20262/mnonna/outputs/eval"
OUT = sys.argv[1] if len(sys.argv) > 1 else "/w/20262/mnonna/outputs/figures"
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42,
                     "legend.frameon": False, "figure.dpi": 150})
M = {  # key: (label, run base)
    "ego": ("BC with ego history", "step2_bca_w256d4"),
    "w": ("BC", "step3_sbc_drop10_w256d4"),
    "w_sw": ("BC + steering weight", "step3_sbcsw100_drop10_w256d4"),
    "w_hn": ("BC + hard negatives", "step3_hn1p10_m10_b001_w256d4"),
    "u": ("BC", "step4_sbc_drop10_w256d4_normloss"),
    "u_hn": ("BC + hard negatives", "step4_hn1p10_m10_nb10_w256d4_normloss"),
    "u_awr": ("BC + AWR", "step5_awr_t025_w256d4_normloss"),
    "u_norl": ("BC + CQL, RL term off", "step4_bccql3p10_a10_bw100_w256d4_norl"),
    "u_cql": ("BC + CQL", "step3_bccql3p10_a10_bw100_w256d4"),
}
DATA = {}


def rows(name):
    p = os.path.join(D, name + ".json")
    return json.load(open(p))["per_scenario_results"] if os.path.exists(p) else None


def ok(r):
    return "error" not in r and r["goal_completed"] and not r["collided"] and not r["off_road"]


def succ(name):
    r = rows(name)
    if r is None:
        return None
    assert len(r) == 1000, name
    return 100 * np.mean([ok(x) for x in r])


def seeds(base, tag, n=5):
    """Per-seed success; ego-history BC has no ego-masked eval (untagged test eval is the same thing)."""
    out = []
    for s in range(n):
        v = succ(f"{base}_s{s}_test_{tag}")
        if v is None and tag == "egomean":
            v = succ(f"{base}_s{s}_test")
        out.append(v)
    return None if any(v is None for v in out) else np.array(out)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


GROUPS = [["ego"], ["w", "w_sw", "w_hn"], ["u", "u_hn", "u_awr", "u_norl", "u_cql"]]
GROUPS_SLIDE = [["ego"], ["w", "w_hn"], ["u", "u_hn", "u_awr", "u_cql"]]  # the five arms only, for slides


def fig_main(groups=GROUPS, name="fig_main", figsize=(7.0, 3.1)):
    order = [k for g in groups for k in g]
    vals = {k: seeds(M[k][1], "egomean") for k in order}
    expert, tracker = succ("expert_test_log"), succ("tracker_la0.5_g2.0_test_log")
    DATA[name] = {k: vals[k].tolist() for k in order} | {"expert": expert, "route_follower": tracker}
    y, heads, pos = [], [], 0.0
    for gi, g in enumerate(groups):
        if gi:
            pos += 0.6
            heads.append(pos - 0.18)
            pos += 0.6
        for _ in g:
            y.append(pos); pos += 1.0
    y = np.array(y); bottom = y[-1] + 0.55
    fig, (a, b) = plt.subplots(1, 2, figsize=figsize, gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.06}, sharey=True)
    means = np.array([vals[k].mean() for k in order])
    a.barh(y, means, height=0.62, color=BLUE)
    for yi, m in zip(y, means):
        a.text(m + 1.2, yi, f"{m:.1f}", va="center", color=INK)
    a.set_xlim(0, 112); a.set_xticks([0, 25, 50, 75, 100]); a.set_xlabel("Test success (%), mean of 5 seeds")
    a.set_yticks(y); a.set_yticklabels([M[k][0] for k in order]); a.set_ylim(bottom, -1.6); a.tick_params(axis="y", length=0)
    a.xaxis.grid(True, color=GRID, lw=0.6); a.set_axisbelow(True)
    for yy, t in zip(heads, ("rarity-weighted loss, no ego history", "unweighted loss, no ego history")):
        a.text(1.5, yy, t, color=MUTED, fontsize=plt.rcParams["font.size"] - 1, style="italic", va="center")
    for x, lab, ls, yy in ((expert, f"expert {expert:.1f}", "-", -1.25), (tracker, f"route follower{'' if name.startswith('slide') else ', no learning'} {tracker:.1f}", "--", -0.7)):
        b.plot([x, x], [yy + 0.2, bottom], color=MUTED, lw=0.9, ls=ls, zorder=1)
        b.text(x - 0.25, yy, lab, color=MUTED, fontsize=plt.rcParams["font.size"] - 1, ha="right", va="center")
    for yi, k in zip(y, order):
        v = vals[k]
        shown = v[v >= 80]
        b.scatter(shown, np.full(len(shown), yi), s=14, color=BLUE, alpha=0.55, lw=0, zorder=3)
        if v.mean() >= 80:
            b.plot([v.mean()] * 2, [yi - 0.32, yi + 0.32], color=INK, lw=1.4, zorder=4)
        else:
            b.text(80.4, yi, f"← {v.mean():.1f}", va="center", color=MUTED, fontsize=plt.rcParams["font.size"] - 1)
    b.set_xlim(80, 100); b.set_xlabel("Zoom: each seed (dot) and mean (bar)")
    b.xaxis.grid(True, color=GRID, lw=0.6); b.set_axisbelow(True); b.tick_params(axis="y", length=0)
    b.spines["left"].set_visible(False)
    save(fig, name)


def grouped(ax, groups, series, values, colors, ylabel, ymax=108, clear=None, fs=6.5):
    """values[g][s] = array of seed values or None."""
    w = 0.8 / len(series)
    for j, (s, c) in enumerate(zip(series, colors)):
        for i, g in enumerate(groups):
            v = values[g].get(s)
            if v is None:
                continue
            v = np.atleast_1d(v)
            x = i - 0.4 + w * (j + 0.5)
            ax.bar(x, v.mean(), width=w * 0.9, color=c, label=s if i == 0 else None)
            if len(v) > 1:
                ax.errorbar(x, v.mean(), yerr=v.std(ddof=1), color=INK, lw=0.7, capsize=1.5)
            ly = v.mean() + (v.std(ddof=1) if len(v) > 1 else 0) + 1.5
            if clear is not None and clear - 6 < ly < clear + 1.5:  # keep the label off the reference line
                ly = clear + 1.5
            ax.text(x, ly, f"{v.mean():.0f}", ha="center", va="bottom", color=INK, fontsize=fs, zorder=5,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    ax.set_xticks(range(len(groups))); ax.set_xticklabels(groups); ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, ymax); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_ylabel(ylabel)
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)


def fig_route(name="fig_route", figsize=(3.5, 2.5)):
    R = {"BC\nweighted": ("step3_sbc_drop10_w256d4", "step4_sbc_drop10_w256d4_noroute", "step4_sbc_drop10_w256d4_nogoal"),
         "BC + hard neg.\nweighted": ("step3_hn1p10_m10_b001_w256d4", "step4_hn1p10_m10_b001_w256d4_noroute", "step4_hn1p10_m10_b001_w256d4_nogoal"),
         "BC\nunweighted": ("step4_sbc_drop10_w256d4_normloss", "step4_sbc_drop10_w256d4_normloss_noroute", None),
         "BC + CQL": ("step3_bccql3p10_a10_bw100_w256d4", "step4_bccql3p10_a10_bw100_w256d4_noroute", "step4_bccql3p10_a10_bw100_w256d4_nogoal")}
    series = ["oracle route", "no route", "no route, no goal"]
    vals = {g: {s: (seeds(b, "egomean") if b else None) for s, b in zip(series, bases)} for g, bases in R.items()}
    DATA["route"] = {g.replace("\n", " "): {s: (v.tolist() if v is not None else None) for s, v in d.items()} for g, d in vals.items()}
    fig, ax = plt.subplots(figsize=figsize)
    big = figsize[0] > 4
    tr = succ("tracker_la0.5_g2.0_test_log")
    grouped(ax, list(R), series, vals, [BLUE, ORANGE, AQUA], "Test success (%)", clear=tr, fs=8.5 if figsize[0] > 4 else 6.5)
    ax.axhline(tr, color=MUTED, lw=0.9, ls="--", zorder=1); ax.text(3.6, tr, "route\nfollower,\nno learning", color=MUTED, fontsize=8.5 if big else 6.5, ha="left", va="center")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.17), handlelength=1, columnspacing=1, fontsize=9 if big else 7)
    ax.tick_params(axis="x", labelsize=8.5 if big else 6.5)
    save(fig, name)


def fig_traffic():
    series, tags = ["log replay", "reactive (capped IDM)", "reactive (IDM)"], ["egomean", "idmcap", "idm"]
    G = {"BC, ego\nhistory": "ego", "BC\nweighted": "w", "+ hard neg.\nweighted": "w_hn", "BC\nunweighted": "u",
         "+ hard neg.\nunweighted ": "u_hn", "BC + CQL": "u_cql"}
    vals = {g: {s: seeds(M[k][1], t) for s, t in zip(series, tags)} for g, k in G.items()}
    vals["Route\nfollower"] = {s: np.array([succ(f"tracker_la0.5_g2.0_test_{t}")]) for s, t in zip(series, ["log", "idmcap", "idm"])}
    vals["Expert"] = {s: np.array([succ(f"expert_test_{t}")]) for s, t in zip(series, ["log", "idmcap", "idm"])}
    DATA["traffic"] = {g.replace("\n", " "): {s: v.tolist() for s, v in d.items()} for g, d in vals.items()}
    fig, ax = plt.subplots(figsize=(7.0, 2.4))
    grouped(ax, list(vals), series, vals, [BLUE, ORANGE, AQUA], "Test success (%)", ymax=112)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.15), handlelength=1, fontsize=7)
    ax.tick_params(axis="x", labelsize=6.5)
    save(fig, "fig_traffic")


def fig_weights():
    import torch
    d = torch.load("/w/20262/mnonna/ckpt/derived/action_weights_stage_2_6.pt", weights_only=True)
    w, ab, sb = d["weights"].numpy(), d["accel_bins"].numpy(), d["steer_bins"].numpy()
    P = os.path.expanduser("~/WaymoOfflineAgent/data/packed/cql_train")
    meta = json.load(open(os.path.join(P, "meta.json")))
    m = meta["fields"]["action"]
    act = np.fromfile(os.path.join(P, "action.bin"), dtype=m["dtype"]).reshape([meta["n_samples"]] + m["shape"])
    # same lookup as WeightedMSELoss.forward (torch.bucketize(x, bins) - 1, clamped)
    ai = np.clip(np.searchsorted(ab, act[:, 0], side="left") - 1, 0, w.shape[0] - 1)
    si = np.clip(np.searchsorted(sb, act[:, 1], side="left") - 1, 0, w.shape[1] - 1)
    sw = w[ai, si]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.32})
    # the bin edges have zero-width bins at the range joins (duplicate edges); index space keeps every bin visible
    cnt = np.zeros(w.shape); np.add.at(cnt, (ai, si), 1)
    ka, ks = np.diff(ab) > 0, np.diff(sb) > 0
    assert cnt[~ka].sum() == 0 and cnt[:, ~ks].sum() == 0
    w, cnt, ab, sb = w[ka][:, ks], cnt[ka][:, ks], np.unique(ab), np.unique(sb)
    cmap = plt.get_cmap("Blues").copy(); cmap.set_bad("#efefef")
    im = a.imshow(np.ma.masked_where(cnt == 0, np.log10(w)).T, origin="lower", aspect="auto", cmap=cmap, extent=[0, w.shape[0], 0, w.shape[1]])
    xt = [int(np.argmin(np.abs(ab - v))) for v in (-5, -2, 0, 1.5, 4)]
    yt = [int(np.argmin(np.abs(sb - v))) for v in (-0.3, -0.05, 0, 0.05, 0.3)]
    a.set_xticks(xt); a.set_xticklabels(["-5", "-2", "0", "1.5", "4"]); a.set_yticks(yt); a.set_yticklabels(["-0.3", "-0.05", "0", "0.05", "0.3"])
    a.set_xlabel("Expert acceleration (m/s², non-uniform bins)"); a.set_ylabel("Expert steering (rad)")
    cb = fig.colorbar(im, ax=a, pad=0.02); cb.set_label("log10 loss weight"); a.set_title("grey: no training samples", fontsize=7, color=MUTED, loc="right", pad=3); cb.outline.set_visible(False)
    q = np.sort(sw)
    b.plot(q, np.arange(1, len(q) + 1) / len(q) * 100, color=BLUE, lw=2)
    b.set_xscale("log"); b.set_xlabel("Loss weight of a training sample"); b.set_ylabel("Training samples below (%)")
    b.yaxis.grid(True, color=GRID, lw=0.6); b.set_axisbelow(True); b.set_ylim(0, 100)
    stats = {f"share_below_{t}": float(100 * np.mean(sw < t)) for t in (1e-4, 1e-3, 1e-2, 1e-1, 1.0)}
    stats |= {"share_of_samples_in_empty_bins": 0.0, "n_bins_with_samples": int((cnt > 0).sum()), "n_bins": int(cnt.size)}
    stats |= {"median_weight": float(np.median(sw)), "max_weight": float(w.max()), "min_weight": float(w.min()), "n_samples": int(len(sw)),
              "weight_share_of_top_1pct_samples": float(100 * np.sort(sw)[-len(sw) // 100:].sum() / sw.sum())}
    DATA["weights"] = stats
    med = np.median(sw)
    b.axvline(med, color=MUTED, lw=0.8, ls="--"); b.text(med * 1.4, 8, f"median {med:.1e}", color=MUTED, fontsize=7)
    save(fig, "fig_weights")


def fig_quality():
    # the ego-history BC evals predate the jerk metric, so it is not in this figure
    order = ["w", "w_hn", "u", "u_hn", "u_cql"]
    labels = ["BC (weighted)", "+ hard neg. (weighted)", "BC (unweighted)", "+ hard neg. (unweighted)", "BC + CQL"]
    def per(base, key, fn=np.mean):
        out = []
        for s in range(5):
            r = rows(f"{base}_s{s}_test_egomean") or rows(f"{base}_s{s}_test")
            out.append(fn([x[key] for x in r if "error" not in x and key in x]))
        return np.array(out)
    jerk = {k: per(M[k][1], "jerk") for k in order}
    ex = [x["jerk"] for x in rows("expert_test_log") if "jerk" in x]
    tr = [x["jerk"] for x in rows("tracker_la0.5_g2.0_test_log") if "jerk" in x]
    fails = {k: {m: 100 * (per(M[k][1], m) if m != "goal missed" else 1 - per(M[k][1], "goal_completed")) for m in ("collided", "off_road", "goal missed")} for k in order}
    DATA["quality"] = {"jerk": {k: v.tolist() for k, v in jerk.items()} | {"expert": float(np.mean(ex)) if ex else None, "route_follower": float(np.mean(tr)) if tr else None},
                       "failures": {k: {m: v.tolist() for m, v in d.items()} for k, d in fails.items()}}
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.5), gridspec_kw={"wspace": 0.55})
    y = np.arange(len(order))
    jm = np.array([jerk[k].mean() for k in order])
    a.barh(y, jm, height=0.6, color=BLUE)
    for yi, m in zip(y, jm):
        a.text(max(m, np.mean(ex) if ex else 0) + 0.15, yi, f"{m:.1f}", va="center", color=INK)
    if ex:
        a.axvline(np.mean(ex), color=MUTED, lw=0.9); a.text(np.mean(ex) + 0.15, -0.68, f"expert {np.mean(ex):.1f}", color=MUTED, fontsize=7, va="center")
    a.set_yticks(y); a.set_yticklabels(labels); a.set_ylim(len(order) - 0.5, -0.95); a.tick_params(axis="y", length=0)
    a.set_xlabel("Mean jerk (m/s³), lower is smoother"); a.xaxis.grid(True, color=GRID, lw=0.6); a.set_axisbelow(True); a.set_xlim(0, jm.max() * 1.15)
    modes, cols = ["collided", "off_road", "goal missed"], [BLUE, ORANGE, AQUA]
    sub = order
    h = 0.8 / 3
    for j, (m, c) in enumerate(zip(modes, cols)):
        v = np.array([fails[k][m].mean() for k in sub])
        yy = np.arange(len(sub)) - 0.4 + h * (j + 0.5)
        b.barh(yy, v, height=h * 0.9, color=c, label=m.replace("_", "-"))
        for yi, vi in zip(yy, v):
            b.text(vi + 0.1, yi, f"{vi:.1f}", va="center", color=INK, fontsize=6.5)
    b.set_yticks(np.arange(len(sub))); b.set_yticklabels(labels); b.invert_yaxis(); b.tick_params(axis="y", length=0)
    b.set_xlabel("Scenarios (%)"); b.xaxis.grid(True, color=GRID, lw=0.6); b.set_axisbelow(True)
    b.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.4, 1.16), handlelength=1, columnspacing=1, fontsize=7)
    save(fig, "fig_quality")


def fig_stability():
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    rowsy = [("BC, best-val checkpoint", "w", "egomean", 10), ("BC, last checkpoint", "w", "egomean_last", 5),
             ("BC + steering weight, best-val", "w_sw", "egomean", 10), ("BC + steering weight, last", "w_sw", "egomean_last", 5),
             ("BC unweighted, best-val", "u", "egomean", 5)]
    DATA["stability"] = {}
    for i, (lab, k, tag, n) in enumerate(rowsy):
        v = seeds(M[k][1], tag, n)
        DATA["stability"][lab] = v.tolist()
        ax.scatter(v, np.full(len(v), i), s=16, color=BLUE, alpha=0.55, lw=0, zorder=3)
        ax.plot([v.mean()] * 2, [i - 0.3, i + 0.3], color=INK, lw=1.4, zorder=4)
        ax.text(100.6, i, f"n={n}", color=MUTED, fontsize=6.5, va="center")
    ax.set_yticks(range(len(rowsy))); ax.set_yticklabels([r[0] for r in rowsy]); ax.invert_yaxis(); ax.tick_params(axis="y", length=0)
    ax.set_xlim(78, 100); ax.set_xlabel("Test success (%): each seed (dot), mean (bar)")
    ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    save(fig, "fig_stability")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for f in (fig_main, fig_route, fig_traffic, fig_weights, fig_quality, fig_stability):
        f()
    # slide versions: fewer rows / larger type at the same pixel size
    with plt.rc_context({"font.size": 10}):
        fig_main(GROUPS_SLIDE, "slide_main", (7.0, 3.3))
    with plt.rc_context({"font.size": 10.5}):
        fig_route("slide_route", (4.6, 3.3))
    json.dump(DATA, open(os.path.join(OUT, "figure_data.json"), "w"), indent=1)
    print(json.dumps(DATA["weights"], indent=1))
