"""NumPy re-implementation of upstream `run_evaluation.state_to_feature_dict`.

The upstream version indexes JAX device arrays element by element (`.item()`, `.at[].set`),
so every rollout step does thousands of tiny GPU dispatches and syncs (~7.5 s of ~9.5 s per
scenario). This version copies the state to host once per step and caches the static map
arrays per scenario. Outputs match upstream (see test_fast_features.py), including its
quirks, because the trained policies expect exactly those features.

Variants (each checked against the data the policy was trained on, test_features_vs_training.py):
  unified           MLP BC / CQL training features (stage_3_offline_rl preprocessing).
  unified_upstream  upstream run_evaluation exactly. Differs from training in one way: when
                    fewer than num_closest_agents other agents are valid, it appends the SDC
                    itself as an "agent" (training skips it explicitly), so policies see an
                    input they were never trained on.
  stage26           Transformer BC training features (stage 2.6 preprocessing): no route,
                    placeholder rules [dist_to_stop_sign, 0, TL unknown]; the SDC is appended
                    as in its training data. (Upstream stage 2.7 evaluate drops it instead.)
"""
import jax
import numpy as np

import spatial_route

from src.shared.utils import normalize_angle


class FastFeaturizer:
    def __init__(self, initial_state, map_data_dict, config, variant="unified", route_mode="log"):
        assert variant in ("unified", "unified_upstream", "stage26"), variant
        assert route_mode in ("log", "spatial") and (route_mode == "log" or variant == "unified"), route_mode
        self.variant = variant
        self.route_mode = route_mode  # spatial: timing-free route (spatial_route.py)
        self.skip_sdc_agent = variant == "unified"
        self.config = config
        self.map_data_dict = map_data_dict
        self.sdc = int(np.argmax(np.asarray(initial_state.object_metadata.is_sdc)))
        self.object_types = np.asarray(initial_state.object_metadata.object_types)
        self.log_xy = np.asarray(initial_state.log_trajectory.xy[self.sdc])
        self.route_path, self.route_end_yaw = spatial_route.logged_path(
            self.log_xy, np.asarray(initial_state.log_trajectory.valid[self.sdc]),
            np.asarray(initial_state.log_trajectory.yaw[self.sdc]))
        tl = initial_state.log_traffic_light
        self.tl_lane_ids = None if tl is None else np.asarray(tl.lane_ids)
        self.tl_state = None if tl is None else np.asarray(tl.state)

        lanes = list(map_data_dict['lane_polylines'].values())
        self.lane_points = np.vstack(lanes)[:, :2] if lanes else None
        crosswalks = list(map_data_dict['crosswalk_polygons'].values())
        self.crosswalk_points = np.vstack(crosswalks)[:, :2] if crosswalks else None
        stops = map_data_dict['stopsign_positions']
        self.stop_positions = np.array([d['position'][:2] for d in stops.values()]) if stops else None
        self.stop_controlled_lanes = set()
        for d in stops.values():
            self.stop_controlled_lanes.update(d['controls_lanes'])

    def _current_lane_id(self, ego_pos, ego_heading):
        # Same scan and tie-breaking as upstream find_current_lane_id_live.
        best_lane_id, min_dist = None, float('inf')
        ego_dir_vec = np.array([np.cos(ego_heading), np.sin(ego_heading)])
        for lane_id, polyline in self.map_data_dict['lane_polylines'].items():
            distances = np.linalg.norm(polyline[:, :2] - ego_pos, axis=1)
            idx = np.argmin(distances)
            dist = distances[idx]
            if dist < min_dist:
                if idx < len(polyline) - 1:
                    lane_dir = polyline[idx + 1, :2] - polyline[idx, :2]
                else:
                    lane_dir = polyline[idx, :2] - polyline[idx - 1, :2]
                if np.dot(lane_dir, ego_dir_vec) > 0:
                    min_dist, best_lane_id = dist, lane_id
        return best_lane_id if min_dist < 5.0 else None

    def _closest_points(self, points, ego_pos, rot_matrix, n):
        out = np.zeros((n, 2), dtype=np.float32)
        if points is not None:
            idx = np.argsort(np.linalg.norm(points - ego_pos, axis=1))[:n]
            transformed = np.dot(rot_matrix, (points[idx] - ego_pos).T).T
            out[:transformed.shape[0], :] = transformed
        return out

    def __call__(self, state):
        cfg, sdc = self.config, self.sdc
        tr = jax.device_get(state.sim_trajectory)
        ts = int(state.timestep)
        x, y, vx, vy, yaw = tr.x[:, ts], tr.y[:, ts], tr.vel_x[:, ts], tr.vel_y[:, ts], tr.yaw[:, ts]

        ego_pos = np.array([x[sdc], y[sdc]])
        ego_heading = float(yaw[sdc])
        rot_matrix = np.array([[np.cos(ego_heading), np.sin(ego_heading)],
                               [-np.sin(ego_heading), np.cos(ego_heading)]])

        # 1. Ego
        current_speed = float(np.linalg.norm([vx[sdc], vy[sdc]]))
        if ts > 0:
            prev_speed = float(np.linalg.norm([tr.vel_x[sdc, ts - 1], tr.vel_y[sdc, ts - 1]]))
            acceleration = (current_speed - prev_speed) / 0.1
            yaw_rate = normalize_angle(ego_heading - float(tr.yaw[sdc, ts - 1])) / 0.1
        else:
            acceleration, yaw_rate = 0.0, 0.0
        ego_features = np.array([current_speed, acceleration, yaw_rate], dtype=np.float32)

        # 2. Agents: nearest valid agents by distance over all objects (stable sort, as jnp).
        # The SDC gets distance inf, so it is only reached when fewer agents are valid.
        dist = np.linalg.norm(np.stack([x, y], axis=-1) - ego_pos, axis=1)
        dist[sdc] = np.inf
        order = np.argsort(dist, kind='stable')
        agents = np.zeros((cfg.num_closest_agents, 10), dtype=np.float32)
        valid = tr.valid[:, ts]
        n = 0
        for i in order:
            if n >= cfg.num_closest_agents:
                break
            if i == sdc and self.skip_sdc_agent:
                continue
            if valid[i]:
                type_vec = np.zeros(3, dtype=np.float32)
                if self.object_types[i] in [1, 2, 3]:
                    type_vec[self.object_types[i] - 1] = 1.0
                agents[n, :] = np.concatenate([
                    np.dot(rot_matrix, np.array([x[i], y[i]]) - ego_pos),
                    np.dot(rot_matrix, np.array([vx[i], vy[i]])),
                    [normalize_angle(float(yaw[i]) - ego_heading), float(tr.length[i, ts]), float(tr.width[i, ts])],
                    type_vec])
                n += 1

        # 3. Map
        lanes = self._closest_points(self.lane_points, ego_pos, rot_matrix, cfg.num_closest_map_points)
        crosswalks = self._closest_points(self.crosswalk_points, ego_pos, rot_matrix, cfg.num_closest_crosswalk_points)

        dist_to_stop_sign = cfg.max_dist
        if self.stop_positions is not None:
            dist_to_stop_sign = np.min(np.linalg.norm(self.stop_positions - ego_pos, axis=1))

        if self.variant == "stage26":
            return {
                'ego': ego_features,
                'agents': agents,
                'lanes': lanes,
                'crosswalks': crosswalks,
                'rules': np.array([dist_to_stop_sign, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            }

        # 4. Route and rules
        goal = self.log_xy[-1]
        distance_to_goal = np.linalg.norm(goal - ego_pos)
        dir_to_goal_ego = np.dot(rot_matrix, goal - ego_pos)
        dir_norm = np.linalg.norm(dir_to_goal_ego)
        if dir_norm > 1e-4:
            dir_to_goal_ego /= dir_norm
        if self.route_mode == "spatial":
            route = spatial_route.route_points(self.route_path, self.route_end_yaw, ego_pos, rot_matrix)
        else:
            future = self.log_xy[np.clip(np.arange(ts + 5, ts + 51, 5), 0, 90)]
            route = np.dot(rot_matrix, (future - ego_pos).T).T

        lane_id = self._current_lane_id(ego_pos, ego_heading)
        tl_state_enum = 0
        if lane_id and self.tl_lane_ids is not None:
            mask = (self.tl_lane_ids == lane_id).any(axis=-1)
            if mask.any():
                tl_state_enum = int(self.tl_state[np.argmax(mask), ts])
        tl_state_vec = np.zeros(4, dtype=np.float32)
        if tl_state_enum in [3, 6]: tl_state_vec[0] = 1.0
        elif tl_state_enum in [2, 5, 8]: tl_state_vec[1] = 1.0
        elif tl_state_enum in [1, 4, 7]: tl_state_vec[2] = 1.0
        else: tl_state_vec[3] = 1.0
        is_stop_controlled = 1.0 if lane_id in self.stop_controlled_lanes else 0.0

        return {
            'ego': ego_features,
            'agents': agents,
            'lanes': lanes,
            'crosswalks': crosswalks,
            'route': route.astype(np.float32),
            'rules': np.concatenate([
                np.array([distance_to_goal, dir_to_goal_ego[0], dir_to_goal_ego[1], dist_to_stop_sign, is_stop_controlled]),
                tl_state_vec]).astype(np.float32),
        }
