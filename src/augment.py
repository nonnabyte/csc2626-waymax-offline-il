"""Strong-BC training augmentations (arm 2), applied to raw (unnormalized) feature batches.

Feature layout (stage_3_offline_rl/preprocess.py), all in the ego frame at time t:
  ego        [speed, accel, yaw_rate]; accel and yaw_rate are finite differences to t-1
  agents     15 x [x, y, vx, vy, heading, length, width, type one-hot x3], zero rows = padding
  lanes      50 x [x, y], crosswalks 10 x [x, y], zero rows = padding
  route      10 x [x, y], logged SDC positions at t+0.5s .. t+5s
  rules      [dist_to_goal, goal_dir_x, goal_dir_y, dist_to_stop_sign, is_stop_controlled, tl x4]
Actions are [acceleration, steering curvature] of Waymax's InvertibleBicycleModel.

ego_dropout (ChauffeurNet's past-motion dropout): with probability p, accel and yaw_rate are
set to their training mean, i.e. 0 after normalization. Speed is kept.

perturb_pose (ChauffeurNet's synthesized perturbations): with probability p, the ego pose is
moved by a lateral offset dy ~ U(-lat, lat) m and heading offset dth ~ U(-yaw, yaw) rad, and
every ego-frame feature is re-expressed in the perturbed frame. The target steering becomes
  expert steering + kappa_pp(perturbed) - kappa_pp(logged),
where kappa_pp = 2 y_L / L^2 is the pure-pursuit curvature to the first route point at least
min_lookahead m away; with no perturbation it is the expert action. Acceleration is kept.
Samples below min_speed, or with no route point that far, are left unperturbed. The set of
closest agents / map points is not re-selected (small offsets).
"""
import torch

MAX_STEERING = 0.8  # TrainingConfig.MAX_STEERING_ANGLE (clip range of the expert actions)


def _to_frame(xy, c, s, dy):
    """Points in the logged ego frame -> frame of the ego moved by (0, dy) and rotated by
    dth (c, s = cos, sin of dth): R(-dth) (p - (0, dy)), as preprocess.py's rot_matrix."""
    x, y = xy[..., 0], xy[..., 1] - dy
    return torch.stack([c * x + s * y, -s * x + c * y], dim=-1)


def _rotate(v, c, s):
    return torch.stack([c * v[..., 0] + s * v[..., 1], -s * v[..., 0] + c * v[..., 1]], dim=-1)


def _wrap(a):
    return torch.remainder(a + torch.pi, 2 * torch.pi) - torch.pi


def lookahead_index(route, min_lookahead):
    """Index of the first route point >= min_lookahead away, and whether one exists."""
    far = route.norm(dim=-1) >= min_lookahead
    return far.int().argmax(dim=1), far.any(dim=1)


def pure_pursuit(route, idx):
    """Pure-pursuit curvature 2 y_L / L^2 to route point idx (per sample)."""
    p = route[torch.arange(len(idx), device=route.device), idx]
    return 2 * p[:, 1] / (p ** 2).sum(-1).clamp_min(1e-6)


def transform_state(st, dy, dth):
    """Re-express a feature batch in the frame of the ego offset by dy and rotated by dth
    (per-sample tensors of shape (B,)). Ego features are frame-invariant and kept."""
    c, s = torch.cos(dth), torch.sin(dth)
    out = dict(st)
    b1, b2 = (lambda t: t[:, None]), (lambda t: t[:, None, None])

    a = st["agents"]
    valid = (a != 0).any(-1, keepdim=True)
    agents = torch.cat([_to_frame(a[..., 0:2], b1(c), b1(s), b1(dy)), _rotate(a[..., 2:4], b1(c), b1(s)),
                        _wrap(a[..., 4:5] - b2(dth)), a[..., 5:]], dim=-1)
    out["agents"] = torch.where(valid, agents, a)
    for k in ("lanes", "crosswalks"):
        p = st[k]
        out[k] = torch.where((p != 0).any(-1, keepdim=True), _to_frame(p, b1(c), b1(s), b1(dy)), p)
    out["route"] = _to_frame(st["route"], b1(c), b1(s), b1(dy))

    r = st["rules"]
    goal = _to_frame((r[:, 0:1] * r[:, 1:3])[:, None], b1(c), b1(s), b1(dy)).squeeze(1)
    dist = goal.norm(dim=-1, keepdim=True)
    direction = torch.where(dist > 1e-4, goal / dist.clamp_min(1e-4), r[:, 1:3])
    out["rules"] = torch.cat([dist, direction, r[:, 3:]], dim=-1)
    return out


class StrongBCAugment:
    def __init__(self, ego_mean, ego_dropout=0.0, perturb_prob=0.0, lat=1.0, yaw=0.1,
                 min_lookahead=6.0, min_speed=2.0, generator=None):
        self.ego_mean = ego_mean
        self.ego_dropout, self.perturb_prob = ego_dropout, perturb_prob
        self.lat, self.yaw = lat, yaw
        self.min_lookahead, self.min_speed = min_lookahead, min_speed
        self.g = generator

    def _rand(self, n, device):
        return torch.rand(n, device=device, generator=self.g)

    def __call__(self, st, action):
        n, device = action.shape[0], action.device
        if self.perturb_prob > 0:
            idx, ok = lookahead_index(st["route"], self.min_lookahead)
            k0 = pure_pursuit(st["route"], idx)
            apply = (self._rand(n, device) < self.perturb_prob) & ok & (st["ego"][:, 0] >= self.min_speed)
            dy = (self._rand(n, device) * 2 - 1) * self.lat * apply
            dth = (self._rand(n, device) * 2 - 1) * self.yaw * apply
            st = transform_state(st, dy, dth)
            k1 = pure_pursuit(st["route"], idx)
            steer = torch.where(apply, (action[:, 1] + k1 - k0).clamp(-MAX_STEERING, MAX_STEERING), action[:, 1])
            action = torch.stack([action[:, 0], steer], dim=1)
        if self.ego_dropout > 0:
            drop = self._rand(n, device) < self.ego_dropout
            ego = st["ego"].clone()
            ego[drop, 1:] = self.ego_mean[1:]
            st = {**st, "ego": ego}
        return st, action
