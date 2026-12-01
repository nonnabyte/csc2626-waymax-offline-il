"""Timing-free route input ("spatial" route).

The upstream route input is the logged SDC position 0.5, 1.0, ..., 5.0 s ahead (fast_features.py),
which tells the policy both where and when the human drove. This replacement keeps only where:
points on the logged SDC path at fixed arc-length distances ahead of the ego's projection onto
that path. Past the end of the logged path the route continues straight along the logged final
heading, so the input does not reveal where the human stopped (cf. V-Max, arXiv 2503.08388, on
logged trajectories encoding stops). Training (pack_spatial_route.py) and evaluation
(fast_features.py, route_mode="spatial") both call route_points().
"""
import numpy as np

DISTANCES = np.array([5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 65.0, 80.0, 100.0])


def logged_path(xy, valid, yaw):
    """Valid logged SDC positions in time order (M, 2) and the yaw at the last valid step."""
    v = np.asarray(valid, bool)
    if not v.any():
        return np.zeros((1, 2)), 0.0
    return np.asarray(xy, np.float64)[v], float(np.asarray(yaw, np.float64)[v][-1])


def project(path, p):
    """Arc-length table of the polyline and the arc length of the closest point on it to p."""
    seg = path[1:] - path[:-1]
    seglen = np.sqrt((seg ** 2).sum(1))
    cum = np.concatenate([[0.0], np.cumsum(seglen)])
    if len(path) < 2:
        return cum, 0.0
    t = np.clip(((p - path[:-1]) * seg).sum(1) / np.maximum(seglen ** 2, 1e-12), 0.0, 1.0)
    d2 = ((path[:-1] + t[:, None] * seg - p) ** 2).sum(1)
    i = int(np.argmin(d2))
    return cum, float(cum[i] + t[i] * seglen[i])


def route_points(path, end_yaw, ego_pos, rot_matrix, distances=DISTANCES):
    """(len(distances), 2) float32 route points in the ego frame (rot_matrix as fast_features)."""
    p = np.asarray(ego_pos, np.float64)
    cum, s0 = project(path, p)
    s = s0 + distances
    length = cum[-1]
    on = np.minimum(s, length)
    if len(path) > 1:
        pts = np.stack([np.interp(on, cum, path[:, 0]), np.interp(on, cum, path[:, 1])], axis=1)
    else:
        pts = np.repeat(path[:1], len(s), axis=0)
    pts = pts + np.maximum(s - length, 0.0)[:, None] * np.array([np.cos(end_yaw), np.sin(end_yaw)])
    return (np.asarray(rot_matrix, np.float64) @ (pts - p).T).T.astype(np.float32)


def route_progress(path, final_pos):
    """Fraction of the logged path length covered at final_pos (projection), None if path < 1 m."""
    cum, s = project(path, np.asarray(final_pos, np.float64))
    return s / cum[-1] if cum[-1] > 1.0 else None
