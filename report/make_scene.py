"""Scene inset for the overview figure: what the policy observes at the first policy step."""
import sys, os, numpy as np
sys.path.insert(0, "/w/20262/mnonna/csc2626/src")
import spatial_route
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 7, "font.family": "serif", "font.serif": ["Liberation Serif"], "pdf.fonttype": 42})
BLUE, ORANGE, INK = "#257de0", "#f47230", "#191919"
f, out = sys.argv[1], sys.argv[2]
half = float(sys.argv[3]) if len(sys.argv) > 3 else 34
ahead = float(sys.argv[4]) if len(sys.argv) > 4 else 24
T0 = 10
d = dict(np.load(f, allow_pickle=True))
sdc = int(d["sdc"]); X, Y, YAW, V = d["p2_x"], d["p2_y"], d["p2_yaw"], d["p2_valid"]
ego = np.array([X[sdc, T0], Y[sdc, T0]], float)
a = np.pi / 2 - float(YAW[sdc, T0]); c, s = np.cos(a), np.sin(a)
rot = lambda x, y: ((x - ego[0]) * c - (y - ego[1]) * s, (x - ego[0]) * s + (y - ego[1]) * c)
path = d["log_xy"].astype(float)
e = path[-1] - path[-6]; end_yaw = float(np.arctan2(e[1], e[0]))
cum, s0 = spatial_route.project(path, ego)
print("path length ahead", cum[-1] - s0)
rp = spatial_route.route_points(path, end_yaw, ego, np.eye(2)) + ego
rx, ry = rot(rp[:, 0], rp[:, 1])
gx, gy = rot(d["rg_x"], d["rg_y"])
cx, cy = 0.0, ahead
near = d["rg_valid"] & (np.abs(gx - cx) < half) & (np.abs(gy - cy) < half)
lane = near & np.isin(d["rg_types"], (1, 2, 3)); edge = near & np.isin(d["rg_types"], (15, 16))
fig = plt.figure(figsize=(1.62, 1.62)); ax = fig.add_axes([0.01, 0.01, 0.98, 0.98])
ax.scatter(gx[lane], gy[lane], s=0.35, color="#d4d4d4", linewidths=0, zorder=1, rasterized=True)
ax.scatter(gx[edge], gy[edge], s=1.3, color="#4d4d4d", linewidths=0, zorder=2, rasterized=True)
def box(x, y, yaw, l, w):
    cc, ss = np.cos(yaw), np.sin(yaw)
    p = np.array([[l/2, w/2], [l/2, -w/2], [-l/2, -w/2], [-l/2, w/2]])
    return np.stack([x + p[:, 0]*cc - p[:, 1]*ss, y + p[:, 0]*ss + p[:, 1]*cc], 1)
L, W = d["p2_len"], d["p2_wid"]
for j in np.where(V[:, T0])[0]:
    bx, by = rot(X[j, T0], Y[j, T0])
    if abs(bx - cx) > half or abs(by - cy) > half: continue
    b = box(bx, by, YAW[j, T0] + a, L[j, T0], W[j, T0])
    ax.fill(b[:, 0], b[:, 1], facecolor=BLUE if j == sdc else "#9e9e9e", edgecolor=INK if j == sdc else "white", linewidth=0.4, zorder=6 if j == sdc else 3)
ax.plot(np.r_[0, rx], np.r_[0, ry], color=ORANGE, lw=0.7, zorder=4)
ax.scatter(rx, ry, s=9, marker="D", color=ORANGE, edgecolors="white", linewidths=0.4, zorder=5)
for (txt, xy, xyt, ha) in eval(sys.argv[5]) if len(sys.argv) > 5 else []:
    ax.annotate(txt, xy, xyt, ha=ha, va="center", fontsize=6.5, color=INK, zorder=9,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=1.0),
                arrowprops=dict(arrowstyle="-", color="#666666", lw=0.5, shrinkA=0, shrinkB=1))
ax.set_xlim(cx - half, cx + half); ax.set_ylim(cy - half, cy + half); ax.set_aspect("equal")
ax.set_xticks([]); ax.set_yticks([])
for sp in ax.spines.values(): sp.set_color("#999999"); sp.set_linewidth(0.6)
fig.savefig(out + ".pdf", dpi=400); fig.savefig(out + ".png", dpi=400)
