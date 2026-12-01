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


def tiles(fig, y, items, height=0.2, head=20, sub=14.5):
    """Row of equal panels across the text width: bold head + muted line. Returns the y below."""
    gap = 0.025; tw = (R - L - (len(items) - 1) * gap) / len(items)
    for i, (h, s) in enumerate(items):
        x = L + i * (tw + gap)
        panel(fig, x, y, tw, height)
        fig.text(x + 0.022, y - 0.042, h, fontsize=head, color=INK, weight="bold", va="top")
        para(fig, x + 0.022, y - 0.042 - head * 1.75 / 72 / H, s, sub, tw - 0.044, color=MUTED)
    return y - height


def item(fig, x, y, head, sub, width, hs=21, ss=15):
    """Bold statement with one muted line of explanation. Returns the y below."""
    y = para(fig, x, y, head, hs, width, weight="bold", lead=1.25)
    return para(fig, x, y - 0.008, sub, ss, width, color=MUTED) - 0.045


def label(fig, x, y, text):
    fig.text(x, y, text, fontsize=14, color=BLUE, weight="bold", va="top")
    return y - 0.06


def s1():
    fig, y = slide("Does offline RL or hard-negative training beat plain behaviour cloning for driving?", 1)
    y = para(fig, L, y, "Driving policies usually add machinery on top of behaviour cloning, "
                        "but the reported gains are rarely compared under equal conditions.", 18.5, 0.80, lead=1.4) - 0.06
    y = label(fig, L, y, "Our approach: a controlled comparison in the Waymax simulator")
    tiles(fig, y, [("5 methods", "BC, BC without ego history, + hard negatives, + CQL, + AWR"),
                   ("Equal conditions", "same network, same tuning budget, chosen on validation"),
                   ("5 seeds each", "1,000 held-out scenarios, then a fresh 1,000")], height=0.215)
    return fig


def s2():
    fig, y = slide("Metric: closed-loop success over 8-second rollouts", 2)
    y = label(fig, L, y, "A rollout succeeds only if all three hold")
    y = tiles(fig, y, [("Reaches the goal", "within 3 m of the logged end"),
                       ("No collision", "with any road user"),
                       ("Stays on the road", "never leaves the road")], height=0.16, sub=14) - 0.075
    y = label(fig, L, y, "Reference points on the same test set")
    half = (R - L) / 2
    for i, (num, txt) in enumerate((("98.6%", "human driver, replayed"), ("94.9%", "following the route, no learning"))):
        x = L + i * half
        fig.text(x, y, num, fontsize=40, color=INK, weight="bold", va="top")
        fig.text(x, y - 0.105, txt, fontsize=15, color=MUTED, va="top")
    return fig


def s3():
    fig, y = slide("Two fixes make plain BC match the expert; the add-ons then add nothing", 3)
    iw = 0.63
    image(fig, "slide_main.png", L, y + 0.012, iw)
    x = L + iw + 0.035; cw = R - x
    yy = item(fig, x, y + 0.004, "40.5 → 90.8", "hide the policy's own past actions", cw)
    yy = item(fig, x, yy, "90.8 → 98.2", "drop the rarity weights in the loss", cw)
    item(fig, x, yy, "+0.1, −0.1, −2.3", "hard negatives, AWR and CQL on top of that", cw)
    return fig


def s4():
    fig, y = slide("The add-ons were fixing the loss, and everything leans on the route", 4)
    iw = 0.45
    image(fig, "slide_route.png", L, y + 0.012, iw)
    x = L + iw + 0.05; cw = R - x
    yy = item(fig, x, y + 0.004, "Add-ons were compensating", "Hard negatives (+6.8) and CQL (+5.1) only helped the badly weighted BC.", cw)
    yy = item(fig, x, yy, "The route does the work", "Without the logged route, the best method reaches about 40%.", cw)
    yy = label(fig, x, yy - 0.01, "Next week")
    para(fig, x, yy, "Experiments are complete: write the report. Open question: a route built from the map.", 15, cw, color=INK)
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
