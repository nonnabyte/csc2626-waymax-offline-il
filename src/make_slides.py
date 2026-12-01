"""4-slide class presentation (PDF + one PNG per slide) from the report figures.
Usage: python make_slides.py [FIG_DIR] [OUT_DIR]"""
import os, sys, textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch

FIG = sys.argv[1] if len(sys.argv) > 1 else "/w/20262/mnonna/outputs/figures"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/w/20262/mnonna/outputs/slides"
W, H = 13.333, 7.5
INK, MUTED, BLUE, RULE, PANEL = "#191919", "#666666", "#257de0", "#d9d9d9", "#f3f6fa"
L, R = 0.055, 0.945  # left / right margins (figure fraction)
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})


def wrap(text, size, width_frac, weight="normal"):
    em = 0.615 if weight == "bold" else 0.535  # mean glyph advance of DejaVu Sans, erring wide
    return textwrap.wrap(text, max(10, int(width_frac * W / (em * size / 72))), break_on_hyphens=False)


def para(fig, x, y, text, size, width, color=INK, weight="normal", lead=1.32):
    """Left-aligned wrapped text with its top at y; returns the y below it."""
    lh = size * lead / 72 / H
    for line in wrap(text, size, width, weight):
        fig.text(x, y, line, fontsize=size, color=color, weight=weight, va="top", ha="left")
        y -= lh
    return y


def bullets(fig, x, y, items, size, width, gap=0.022):
    ind = 0.018
    for it in items:
        fig.text(x, y, "•", fontsize=size, color=BLUE, va="top", ha="left")
        y = para(fig, x + ind, y, it, size, width - ind) - gap
    return y


def slide(title, n):
    fig = plt.figure(figsize=(W, H), dpi=144)
    fig.patch.set_facecolor("white")
    y = para(fig, L, 0.925, title, 27, R - L, weight="bold", lead=1.22)
    fig.add_artist(plt.Line2D([L, R], [y - 0.008] * 2, color=RULE, lw=1.2))
    fig.text(L, 0.035, "CSC2626 project · Controlled comparison of imitation and offline RL for driving", fontsize=10.5, color=MUTED, va="center")
    fig.text(R, 0.035, f"{n} / 4", fontsize=10.5, color=MUTED, va="center", ha="right")
    return fig, y - 0.045


def image(fig, name, x, top, width):
    im = plt.imread(os.path.join(FIG, name))
    h = width * W / H * im.shape[0] / im.shape[1]
    ax = fig.add_axes([x, top - h, width, h]); ax.imshow(im, interpolation="lanczos"); ax.axis("off")
    return top - h


def panel(fig, x, top, width, height):
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_zorder(-1)
    ax.add_patch(FancyBboxPatch((x, top - height), width, height, boxstyle="round,pad=0,rounding_size=0.012",
                                facecolor=PANEL, edgecolor="none", mutation_aspect=W / H))


def s1():
    fig, y = slide("Does offline RL or hard-negative training beat plain behaviour cloning for driving?", 1)
    cw = 0.45
    fig.text(L, y, "Why this problem", fontsize=15, color=BLUE, weight="bold", va="top")
    bullets(fig, L, y - 0.062, [
        "Learned driving policies usually add machinery on top of behaviour cloning (BC): offline RL, hard negatives, advantage weighting.",
        "Reported gains are hard to trust: methods differ in network size, tuning effort and number of seeds.",
        "We ask a narrow question: under equal conditions, what does each addition actually buy?"], 17, cw)
    px = 0.535; pw = R - px; pad = 0.025
    fig.text(px + pad, y, "Controlled setup", fontsize=15, color=BLUE, weight="bold", va="top")
    end = bullets(fig, px + pad, y - 0.062, [
        "Waymax simulator, Waymo Open Motion Dataset, closed-loop driving.",
        "Five methods: BC, BC without ego history, + hard negatives, + CQL (offline RL), + AWR.",
        "Same policy network and inputs for every method.",
        "Same tuning budget: 6 configurations each, chosen on validation only.",
        "5 seeds; 1,000 held-out test scenarios, plus a second fresh 1,000."], 16, pw - 2 * pad, gap=0.02)
    panel(fig, px, y + 0.035, pw, (y + 0.035) - (end + 0.02 - 0.035))
    return fig


def s2():
    fig, y = slide("Metric: closed-loop success over 8-second rollouts", 2)
    y = para(fig, L, y, "A rollout counts as a success only if all three hold:", 17, R - L) - 0.02
    gap = 0.025; tw = (R - L - 2 * gap) / 3; th = 0.185
    for i, (head, sub) in enumerate((("Reaches the goal", "ends within 3 m of the logged end point"),
                                     ("No collision", "with any other road user"),
                                     ("Stays on the road", "never leaves the drivable area"))):
        x = L + i * (tw + gap)
        panel(fig, x, y, tw, th)
        fig.text(x + 0.02, y - 0.04, head, fontsize=19, color=INK, weight="bold", va="top")
        para(fig, x + 0.02, y - 0.105, sub, 14, tw - 0.04, color=MUTED)
    y -= th + 0.05
    cw = (R - L - 0.05) / 2
    fig.text(L, y, "Reference points on the same test set", fontsize=15, color=BLUE, weight="bold", va="top")
    bullets(fig, L, y - 0.062, [
        "Logged human driving replayed: 98.6% (ceiling).",
        "Following the given route with no learning: 94.9%."], 16, cw)
    x2 = L + cw + 0.05
    fig.text(x2, y, "Also measured", fontsize=15, color=BLUE, weight="bold", va="top")
    bullets(fig, x2, y - 0.062, [
        "Jerk (smoothness) and the type of each failure.",
        "Stress tests: traffic that reacts to the car, the route input removed, a second held-out test set."], 16, cw)
    return fig


def s3():
    fig, y = slide("Two fixes make plain BC match the expert; the add-ons then add nothing", 3)
    iw = 0.635
    bottom = image(fig, "fig_main.png", L, y + 0.01, iw)
    x = L + iw + 0.03; cw = R - x
    fig.text(x, y, "What we learned", fontsize=15, color=BLUE, weight="bold", va="top")
    yy = bullets(fig, x, y - 0.062, [
        "Hide the policy's own past actions: 40.5% → 90.8%. It was copying itself.",
        "Drop the action-rarity loss weights: 90.8% → 98.2%. Expert: 98.6%.",
        "On that BC: hard negatives +0.1, AWR −0.1, CQL −2.3 points."], 15.5, cw)
    para(fig, L, min(bottom, yy) - 0.035, "The same result holds on a fresh 1,000-scenario test set, at three network sizes, and with traffic that reacts to the car.",
         14.5, R - L, color=MUTED)
    return fig


def s4():
    fig, y = slide("The add-ons were fixing the loss, and everything leans on the route", 4)
    iw = 0.45
    image(fig, "fig_route.png", L, y + 0.015, iw)
    x = L + iw + 0.04; cw = R - x
    fig.text(x, y, "What we learned", fontsize=15, color=BLUE, weight="bold", va="top")
    yy = bullets(fig, x, y - 0.062, [
        "Hard negatives (+6.8) and CQL (+5.1) only helped on the badly weighted BC. They were compensating for the loss.",
        "The policy is given the logged future route. Without it the best method reaches about 40%."], 15.5, cw)
    yy -= 0.02
    fig.text(x, yy, "Next week", fontsize=15, color=BLUE, weight="bold", va="top")
    bullets(fig, x, yy - 0.062, [
        "Experiments are complete: write the report.",
        "Open question for future work: a route built from the map instead of the log."], 15.5, cw)
    return fig


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    with PdfPages(os.path.join(OUT, "slides.pdf")) as pdf:
        for i, f in enumerate((s1, s2, s3, s4), 1):
            fig = f()
            fig.savefig(os.path.join(OUT, f"slide{i}.png"), dpi=144)
            pdf.savefig(fig, dpi=300)
            plt.close(fig)
    print("wrote", OUT)
