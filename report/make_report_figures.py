"""Figures for the final report (path-only route). Numbers are the per-seed test arrival rates of
outputs/spatial_results_tuned.txt (MLP, 5 seeds) and outputs/spatial_results_transformer.txt
(Transformer, 3 seeds). fig_route is a schematic, not data.

Usage: python make_report_figures.py [OUT_DIR]
"""
import os, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

OUT = sys.argv[1] if len(sys.argv) > 1 else "figures"
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "STIXGeneral"],
                     "mathtext.fontset": "stix", "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42,
                     "legend.frameon": False})

# ---------------------------------------------------------------------------------------- fig_results
ROWS = [  # label, MLP seeds, Transformer seeds
    ("BC with ego history", [26.1, 6.5, 20.5, 10.1, 20.4], [11.7, 24.1, 5.5]),
    ("BC, weighted loss", [41.4, 34.9, 39.9, 40.4, 36.7], [46.9, 44.2, 47.3]),
    ("   + hard negatives", [38.9, 37.4, 34.4, 37.4, 37.4], None),
    ("BC, unweighted loss", [62.5, 58.6, 63.1, 66.1, 63.5], [76.3, 71.9, 69.7]),
    ("   + hard negatives", [62.5, 61.5, 65.4, 61.5, 60.8], [77.6, 71.9, 76.2]),
    ("   + AWR", [63.8, 58.6, 57.9, 59.9, 57.2], [69.0, 73.4, 74.0]),
    ("   + CQL", [60.3, 50.5, 58.6, 54.6, 53.0], [73.7, 69.6, 68.9]),
]
EXPERT = 98.7


def fig_results():
    fig, ax = plt.subplots(figsize=(3.45, 2.75))
    n = len(ROWS)
    for i, (label, mlp, tf) in enumerate(ROWS):
        y = n - 1 - i
        if i in (3,):  # separator between the weighted and unweighted groups
            ax.axhline(y + 0.5, color=GRID, lw=0.6, zorder=0)
        for vals, col, mk, dy in ((mlp, BLUE, "o", 0.17), (tf, ORANGE, "D", -0.17)):
            if vals is None:
                continue
            ax.scatter(vals, [y + dy] * len(vals), s=13 if mk == "o" else 11, marker=mk, color=col, alpha=0.55,
                       edgecolors="white", linewidths=0.4, zorder=3)
            m = float(np.mean(vals))
            ax.plot([m, m], [y + dy - 0.15, y + dy + 0.15], color=col, lw=1.8, solid_capstyle="round", zorder=4)
            ax.text(max(vals) + 2.0, y + dy, f"{m:.1f}", va="center", ha="left", fontsize=6.5, color=INK)
    ax.axvline(EXPERT, color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.text(EXPERT - 1.2, n - 0.42, "expert 98.7", ha="right", va="center", fontsize=6.5, color=MUTED)
    ax.set_yticks([])
    for i, r in enumerate(ROWS):
        ax.text(-0.50, n - 1 - i, r[0], transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7.5, color=INK)
    ax.set_ylim(-0.6, n - 0.1)
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 20))
    ax.xaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Arrival rate on the test split (%)")
    handles = [Line2D([], [], marker="o", color=BLUE, lw=0, ms=4.5, label="MLP (5 seeds)"),
               Line2D([], [], marker="D", color=ORANGE, lw=0, ms=4, label="Transformer (3 seeds)"),
               Line2D([], [], color=INK, lw=1.8, label="mean")]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, fontsize=6.5, handletextpad=0.3,
              columnspacing=1.0, borderaxespad=0.2)
    fig.subplots_adjust(left=0.335, right=0.97, top=0.91, bottom=0.15)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_results.{ext}"), dpi=300)
    plt.close(fig)


# ------------------------------------------------------------------------------------------ fig_route
def path_xy(s):
    """Schematic logged path: straight, then a gentle left curve. s = arc length (m) -> (x, y)."""
    s = np.asarray(s, float)
    r, s0 = 90.0, 22.0
    th = np.clip(s - s0, 0, None) / r
    x = np.where(s < s0, s, s0 + r * np.sin(th))
    y = np.where(s < s0, 0.0, r * (1 - np.cos(th)))
    return x, y


def fig_route():
    L = 46.0  # logged path length: the driver brakes to a stop here
    t = np.arange(0.5, 5.01, 0.5)
    s_time = L * (1 - (1 - t / 5.0) ** 2)  # constant deceleration to a stop at 5 s
    d = np.array([5, 10, 15, 20, 30, 40, 50, 65, 80, 100.0])
    fig, axes = plt.subplots(2, 1, figsize=(3.45, 2.2), gridspec_kw=dict(height_ratios=[21, 35]))
    sx, sy = path_xy(np.linspace(0, L, 200))
    endx, endy = path_xy(L)
    yaw = (L - 22.0) / 90.0
    for ax, title in zip(axes, ("(a) Trajectory route: logged position every 0.5 s",
                                "(b) Path-only route: path points at fixed distances")):
        ax.plot(sx, sy, color=MUTED, lw=1.0, zorder=1)
        ax.add_patch(plt.Rectangle((-4.6, -1.0), 4.6, 2.0, facecolor=INK, edgecolor="none", zorder=3))
        ax.text(-2.3, -3.4, "ego", ha="center", va="top", fontsize=6.5, color=INK)
        ax.plot([endx - 1.6 * np.sin(yaw) * 2, endx + 1.6 * np.sin(yaw) * 2],
                [endy + 1.6 * np.cos(yaw) * 2, endy - 1.6 * np.cos(yaw) * 2], color=INK, lw=1.2, zorder=2)
        ax.set_title(title, fontsize=7.5, loc="left", pad=3, color=INK)
        ax.set_aspect("equal")
        ax.set_xlim(-7, 106)
        ax.axis("off")
    axes[0].set_ylim(-8, 13)
    axes[1].set_ylim(-8, 27)
    ax = axes[0]
    px, py = path_xy(s_time)
    ax.scatter(px, py, s=14, color=BLUE, edgecolors="white", linewidths=0.5, zorder=4)
    ax.annotate("0.5 s", (px[0], py[0]), (px[0], py[0] + 4.0), ha="center", fontsize=6.5, color=INK,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5))
    ax.annotate("5 s: logged stop", (px[-1], py[-1]), (px[-1] + 6, py[-1] - 6.5), ha="left", va="center", fontsize=6.5,
                color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5))
    ax.text(62, 12.5, "Spacing = logged speed:\nthe input reveals the\nbraking and the stop.", fontsize=6.5, color=MUTED,
            ha="left", va="top")
    ax = axes[1]
    on = np.minimum(d, L)
    qx, qy = path_xy(on)
    ext = np.maximum(d - L, 0)
    qx, qy = qx + ext * np.cos(yaw), qy + ext * np.sin(yaw)
    ax.plot([endx, qx[-1]], [endy, qy[-1]], color=MUTED, lw=0.9, ls=(0, (3, 2)), zorder=1)
    ax.scatter(qx, qy, s=14, color=ORANGE, marker="D", edgecolors="white", linewidths=0.5, zorder=4)
    ax.annotate("5 m", (qx[0], qy[0]), (qx[0], qy[0] + 4.0), ha="center", fontsize=6.5, color=INK,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5))
    ax.annotate("100 m", (qx[-1], qy[-1]), (qx[-1] - 2, qy[-1] - 6.5), ha="center", fontsize=6.5, color=INK,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5))
    ax.annotate("end of log", (endx, endy), (endx + 7, endy - 5.5), ha="left", va="center", fontsize=6.5, color=INK,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5))
    ax.text(-5, 26.5, "Same spacing at any speed; continues\nstraight past the end of the log.", fontsize=6.5,
            color=MUTED, ha="left", va="top")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.0, hspace=0.22)
    for ext_ in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_route.{ext_}"), dpi=300)
    plt.close(fig)


# --------------------------------------------------------------------------------------- fig_failures
AQUA, YELLOW = "#00b894", "#f2a600"
# mean over seeds, test split, % of scenarios: arrived, collided, off-road (no collision), did not arrive
OUTCOMES = [
    ("BC with ego history", [16.7, 49.3, 13.5, 20.5], [13.8, 51.5, 16.1, 18.6]),
    ("BC, weighted loss", [38.7, 28.2, 9.3, 23.8], [46.1, 19.5, 8.4, 26.0]),
    ("   + hard negatives", [37.1, 30.7, 3.9, 28.3], None),
    ("BC, unweighted loss", [62.8, 12.0, 2.1, 23.1], [72.6, 6.5, 2.1, 18.7]),
    ("   + hard negatives", [62.3, 11.9, 2.8, 23.0], [75.2, 6.2, 0.9, 17.7]),
    ("   + AWR", [59.5, 14.2, 3.9, 22.4], [72.1, 7.2, 1.5, 19.2]),
    ("   + CQL", [55.4, 15.4, 2.5, 26.7], [70.7, 8.0, 1.0, 20.2]),
]


def fig_failures():
    cols = [BLUE, ORANGE, AQUA, YELLOW]
    names = ["arrived", "collision", "off-road", "did not arrive"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.05), sharey=True)
    n = len(OUTCOMES)
    for ax, j, title in zip(axes, (1, 2), ("MLP (5 seeds)", "Transformer (3 seeds)")):
        for i, row in enumerate(OUTCOMES):
            y, vals = n - 1 - i, row[j]
            if vals is None:
                ax.text(50, y, "not run", ha="center", va="center", fontsize=6.5, color=MUTED)
                continue
            left = 0.0
            for v, c in zip(vals, cols):
                ax.barh(y, v, left=left, height=0.62, color=c, edgecolor="white", linewidth=1.2, zorder=3)
                if v >= 5.5:
                    ax.text(left + v / 2, y, f"{v:.0f}", ha="center", va="center", fontsize=6.5,
                            color="white" if c == BLUE else INK, zorder=4)
                left += v
        ax.set_title(title, fontsize=7.5, loc="left", pad=3, color=INK)
        ax.set_xlim(0, 100); ax.set_ylim(-0.55, n - 0.45)
        ax.set_xticks(range(0, 101, 20)); ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("Share of test scenarios (%)")
    for i, row in enumerate(OUTCOMES):
        axes[0].text(-0.43, n - 1 - i, row[0], transform=axes[0].get_yaxis_transform(), ha="left", va="center",
                     fontsize=7.5, color=INK)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=l) for c, l in zip(cols, names)]
    fig.legend(handles=handles, loc="upper right", ncol=4, fontsize=6.5, handlelength=1.0, handleheight=0.9,
               columnspacing=1.2, bbox_to_anchor=(0.99, 1.0))
    fig.subplots_adjust(left=0.185, right=0.985, top=0.83, bottom=0.2, wspace=0.1)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_failures.{ext}"), dpi=300)
    plt.close(fig)


# --------------------------------------------------------------------------------------------- fig_lr
LRS = [3e-5, 1e-4, 3e-4, 1e-3]
LR_VAL = {  # validation arrival (%), seed 0: (MLP over LRS, Transformer over LRS[:3])
    "BC, unweighted": (BLUE, "o", [59.0, 59.0, 63.2, 59.3], [75.4, 74.7, 72.3]),
    "+ hard negatives": (AQUA, "s", [55.9, 59.7, 62.0, 59.9], [73.5, 76.8, 74.8]),
    "+ AWR": (YELLOW, "^", [59.0, 61.6, 59.8, 61.5], [69.3, 69.0, 69.8]),
    "+ CQL": (ORANGE, "D", [55.5, 59.5, 56.1, 53.2], [46.9, 75.2, 65.6]),
}


def fig_lr():
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.2), sharey=True, gridspec_kw={"width_ratios": [4, 3]})
    for ax, j, title in zip(axes, (2, 3), ("MLP", "Transformer")):
        for i, (name, spec) in enumerate(LR_VAL.items()):
            v = spec[j]
            ax.plot(np.arange(len(v)) + (i - 1.5) * 0.085, v, color=spec[0], lw=1.6, marker=spec[1], ms=3.8, markeredgecolor="white",
                    markeredgewidth=0.5, label=name, zorder=3)
        ax.set_title(title, fontsize=7.5, loc="left", pad=3, color=INK)
        k = len(spec[j])
        ax.set_xticks(range(k))
        ax.set_xticklabels(["3e-5", "1e-4", "3e-4", "1e-3"][:k])
        ax.set_xlim(-0.35, k - 0.65)
        ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
        ax.set_xlabel("Learning rate")
    axes[0].set_ylabel("Validation arrival (%)")
    axes[0].set_ylim(42, 80)
    axes[1].annotate("CQL at its initial\nlearning rate", (0.1275, 46.9), (0.45, 51.5), fontsize=6.5, color=INK, ha="left", va="center",
                     arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=6.5, handlelength=1.6, columnspacing=0.9, handletextpad=0.4,
               bbox_to_anchor=(0.54, 1.0))
    fig.subplots_adjust(left=0.135, right=0.985, top=0.83, bottom=0.18, wspace=0.08)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_lr.{ext}"), dpi=300)
    plt.close(fig)


# --------------------------------------------------------------------------------------- fig_overview
def fig_overview():
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(7.0, 2.45))
    ax.set_xlim(0, 100); ax.set_ylim(0, 35); ax.axis("off")
    FIX, ADD = ("#e8f1fd", BLUE), ("#fdebe1", ORANGE)

    def block(x0, x1, y0, y1, title, body="", style=("white", MUTED), tsize=7.5):
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.9",
                                    facecolor=style[0], edgecolor=style[1], linewidth=0.8, zorder=2))
        if body:
            ax.text((x0 + x1) / 2, y1 - 1.5, title, ha="center", va="top", fontsize=tsize, color=INK, fontweight="bold", zorder=3)
            ax.text((x0 + x1) / 2, y1 - 4.4, body, ha="center", va="top", fontsize=6.5, color=INK, linespacing=1.25, zorder=3)
        else:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2, title, ha="center", va="center", fontsize=tsize, color=INK, fontweight="bold", zorder=3)

    def arrow(x0, y0, x1, y1, **kw):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.9, shrinkA=0, shrinkB=0,
                                                              mutation_scale=7, **kw), zorder=1)

    # row 1: the closed loop
    ax.text(0, 34.6, "Closed-loop evaluation", fontsize=7.5, color=MUTED, va="top")
    top, bot = 31.5, 20.5
    block(0, 14.5, bot, top, "Logged scenario", "WOMD, 9 s\n1 s history\n8 s to drive", tsize=7)
    block(18, 43, bot, top, "Observation", "ego speed  ·  15 nearest agents\nlanes, crosswalks, lights\npath-only route (10 points)")
    block(47, 61, bot, top, "Policy", "MLP 256×4\nor Transformer")
    block(65, 78, bot, top, "Action", "acceleration,\nsteering")
    block(82, 100, bot, top, "Waymax", "10 Hz bicycle model\nother agents replay logs\nmetrics: arrival, success")
    mid = (top + bot) / 2
    for a, b in ((14.5, 18), (43, 47), (61, 65), (78, 82)):
        arrow(a, mid, b, mid)
    ax.plot([91, 91, 30], [bot, 17.6, 17.6], color=MUTED, lw=0.9, zorder=1)
    arrow(30, 17.6, 30, bot)
    ax.text(60.5, 18.1, "next state: the policy drives its own states", fontsize=6.5, color=MUTED, ha="center", va="bottom")

    # row 2: training
    ax.text(0, 14.6, "Training on logged data: behaviour cloning", fontsize=7.5, color=MUTED, va="top")
    t2, b2 = 11.3, 0.6
    block(0, 21.5, b2, t2, "Fix 1: ego-history dropout", "ego acceleration and yaw\nrate replaced by their mean", FIX, tsize=7)
    block(23.5, 45, b2, t2, "Fix 2: unweighted BC loss", "squared error to the expert\naction, no rarity weights", FIX, tsize=7)
    block(50, 65, b2, t2, "Hard negatives", "hinge away from\nactions that fail\nin simulation", ADD)
    block(67.5, 82.5, b2, t2, "AWR", "weight samples by\nexp(advantage)", ADD)
    block(85, 100, b2, t2, "CQL", "add a Q-value term\nfrom a conservative\ncritic", ADD)
    ax.text(47.5, (t2 + b2) / 2, "+", fontsize=11, color=MUTED, ha="center", va="center")
    ax.text(75, 12.0, "add-ons, one at a time", fontsize=6.5, color=MUTED, ha="center", va="bottom")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_overview.{ext}"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    fig_results()
    fig_route()
    fig_failures()
    fig_lr()
    fig_overview()
    print("wrote", OUT)
