# ======================================================================================
# metrics.py (Stage 4 - Corrected & Final)
#
# Description:
#   This final version uses the direct, explicit properties of the Trajectory
#   dataclass for maximum clarity and correctness.
#
# Author: Antonio Guillen-Perez
# ======================================================================================

import jax
from jax import numpy as jnp
import numpy as np

from waymax import datatypes
from waymax.metrics import roadgraph as roadgraph_metrics
from waymax.utils.geometry import compute_pairwise_overlaps
from waymax.utils import geometry

# --- Metric Constants (Tunable) ---
COLLISION_IOU_THRESHOLD = 0.5
OFF_ROAD_THRESHOLD = 2.0
GOAL_THRESHOLD = 3.0

def check_collision(
    state: datatypes.SimulatorState,
    sdc_index: int
) -> bool:
    """
    Checks if the SDC has collided with any other valid object during the rollout.
    This definitive version manually constructs the 5-DoF bounding box tensors
    required by the low-level `check_overlap` geometry function.
    """
    sim_traj = state.sim_trajectory
    valid_mask = sim_traj.valid # Shape: (num_objects, num_timesteps)

    # 1. Manually stack the 5 DoF for all agents at all timesteps.
    # The result `all_bboxes_5dof` will have the shape (num_objects, num_timesteps, 5)
    all_bboxes_5dof = sim_traj.stack_fields(['x', 'y', 'length', 'width', 'yaw'])

    # 2. Extract the SDC's trajectory of 5-DoF bboxes
    sdc_bboxes_5dof = all_bboxes_5dof[sdc_index] # Shape: (num_timesteps, 5)
    
    # 3. Define a function to check for collisions in a single timestep
    def check_collision_at_timestep(t):
        # Get the SDC's 5-DoF bbox at this timestep
        sdc_bbox = sdc_bboxes_5dof[t] # Shape: (5,)
        
        # Get all other agents' 5-DoF bboxes and validity at this timestep
        other_agents_bboxes = all_bboxes_5dof[:, t, :] # Shape: (num_objects, 5)
        other_agents_valid = valid_mask[:, t]      # Shape: (num_objects,)

        # 4. Use vmap to efficiently check the SDC against every other agent
        #    The `check_overlap` function takes two tensors of shape (..., 5)
        #    and returns a boolean. `vmap` will broadcast the single sdc_bbox
        #    against the array of other_agents_bboxes.
        #    The output `all_overlaps_at_t` will be a boolean array of shape (num_objects,).
        all_overlaps_at_t = jax.vmap(geometry.has_overlap, in_axes=(None, 0))(sdc_bbox, other_agents_bboxes)

        # 5. We only care about collisions with other *valid* agents.
        #    Create a mask that is True for agents that are not the SDC.
        not_sdc_mask = (jnp.arange(state.num_objects) != sdc_index)
        
        # A collision is an overlap with another agent that is BOTH valid AND not the SDC.
        valid_collisions_mask = all_overlaps_at_t & other_agents_valid & not_sdc_mask
        
        # If any of these are true, a collision happened at this timestep.
        return jnp.any(valid_collisions_mask)

    # 6. Use vmap again to run the single-timestep check across all timesteps
    num_timesteps = state.sim_trajectory.num_timesteps
    collisions_over_time = jax.vmap(check_collision_at_timestep)(jnp.arange(num_timesteps))

    # 7. If any timestep had a collision, the whole scenario has a collision.
    return bool(jnp.any(collisions_over_time))

def check_off_road(
    state: datatypes.SimulatorState,
    sdc_index: int,
    first_sim_step: int = 11,
) -> bool:
    """
    Checks if the SDC drove off the road at any simulated step.

    Uses Waymax's signed-distance test: off-road if any bounding-box corner is on the
    outer side of the nearest road edge (boundary or median). Only steps the policy
    controlled are checked (WOMD current_time_index is 10, so from step 11 on).

    Replaces the upstream check, which (a) looked for edge types 15/16 while the state
    builder labelled every edge 14, so it never fired, and (b) flagged a scenario when the
    SDC got more than OFF_ROAD_THRESHOLD metres away from every edge point, which is
    true for normal driving in wide roads.
    """
    traj = jax.tree_util.tree_map(lambda x: x[sdc_index, :, None, None], state.sim_trajectory)
    offroad = jax.vmap(lambda tr: roadgraph_metrics.is_offroad(tr, state.roadgraph_points))(traj)[:, 0]
    steps = jnp.arange(offroad.shape[0])
    checked = state.sim_trajectory.valid[sdc_index] & (steps >= first_sim_step)
    return bool(jnp.any(offroad & checked))

def check_goal_completion(
    state: datatypes.SimulatorState,
    sdc_index: int
) -> bool:
    """
    Checks if the SDC successfully reached its destination by the end of the rollout.
    """
    # This function is also correct as it uses the .xy property.
    final_sim_position = state.sim_trajectory.xy[sdc_index, -1]
    final_log_position = state.log_trajectory.xy[sdc_index, -1]
    is_final_state_valid = state.sim_trajectory.valid[sdc_index, -1]
    
    distance_to_goal = jnp.linalg.norm(final_sim_position - final_log_position)
    
    return bool((is_final_state_valid) & (distance_to_goal < GOAL_THRESHOLD))