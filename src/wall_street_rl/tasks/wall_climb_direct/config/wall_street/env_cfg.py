# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Wall-climbing task for a Wall Street robot: two tilting propellers (300 deg servos), free-rolling wheels.

Every 20 ms the policy outputs, for each propeller, the force it wants that propeller to put on the robot, as a
2D vector in the robot's side view (body x = forward, body z = up out of the chassis):

    [front_fx, front_fz, rear_fx, rear_fz]   (each in [-1, 1])

The environment turns each vector into a tilt angle (servo target, clamped to the servo's +/-150 deg range) and a
thrust magnitude (|vector| * thrust_max). Thrust only pushes one way: the props blow air away from the robot.

Success = drive to the wall, flip onto it, climb until the "hold" command arrives, then hold still on the wall.
The policy (actor) only sees what the real robot can sense: the IMU (gyro, accelerometer, gravity direction), the
two forward IR distance sensors, the climb/hold command, and its own previous commands. The critic additionally sees the
full simulator state; it is only used during training.
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.physics import PhysxAutoCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass, replace
from isaaclab.visualizers import VisualizerCfg
from isaaclab_physx.physics import PhysxCfg  # was isaaclab_physx (deprecated, removed in Isaac Lab 3.2)
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_ov.physics import OvPhysxCfg

from isaaclab_tasks.utils import PresetCfg

from wall_street_rl.assets import (
    PROP_TORQUE_COEFF,
    RIDE_HEIGHT,
    THRUST_MAX,
    THRUST_TIME_CONSTANT,
    TILT_LIMIT,
    WALL_STREET_CFG,
    WHEEL_DROP,
    WHEEL_RADIUS,
    WHEEL_X,
)

WALL_X = 1.0
"""x position [m] of the wall face, relative to each environment origin."""

WALL_SIZE = (0.2, 2.0, 3.0)
"""Wall box size [m] (thickness, width, height)."""

# Friction vs the robot's rubber-band tyres (the robot's own material is in wall_street_rl/assets/wall_street.py).
# Newton/MuJoCo uses the LARGER of the two values in contact. Deliberately conservative (low) estimates.
# (MuJoCo has a single friction coefficient: only dynamic_friction is used by the default Newton backend.)
WALL_MATERIAL = sim_utils.RigidBodyMaterialCfg(static_friction=0.4, dynamic_friction=0.4, restitution=0.0)
"""Painted drywall."""

FLOOR_MATERIAL = sim_utils.RigidBodyMaterialCfg(static_friction=0.4, dynamic_friction=0.4, restitution=0.0)
"""Carpet. Rolling resistance of the wheels sinking into the pile is not modelled."""


@configclass
class WallClimbPhysicsCfg(PresetCfg):
    """Physics presets. ``default`` (Newton/MuJoCo-Warp) needs no Isaac Sim and runs on any CUDA GPU."""

    isaacsim_physx: PhysxCfg = PhysxCfg(bounce_threshold_velocity=0.2)
    ovphysx: OvPhysxCfg = OvPhysxCfg()
    physx: PhysxAutoCfg = PhysxAutoCfg(isaacsim_physx=isaacsim_physx, ovphysx=ovphysx)
    newton_mjwarp: NewtonCfg = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            # per-environment contact budget: 4 wheels + chassis against floor and wall
            njmax=128,
            nconmax=32,
            cone="pyramidal",
            impratio=1,
            integrator="implicitfast",
        ),
        num_substeps=1,
        debug_mode=False,
        use_cuda_graph=True,
    )
    default: NewtonCfg = newton_mjwarp


@configclass
class WallClimbSceneCfg(InteractiveSceneCfg):
    """Floor + one wall per environment + the robot."""

    robot: ArticulationCfg = replace(WALL_STREET_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    wheel_forces: ContactSensorCfg = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*wheel_.*")
    # a big static box instead of GroundPlaneCfg: the default ground plane USD is downloaded from NVIDIA's asset
    # server, which may not be reachable from cluster compute nodes
    ground: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.CuboidCfg(
            size=(400.0, 400.0, 0.1),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            physics_material=FLOOR_MATERIAL,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3, 0.32, 0.35)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.05)),
    )
    wall: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Wall",
        spawn=sim_utils.CuboidCfg(
            size=WALL_SIZE,
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            physics_material=WALL_MATERIAL,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.7, 0.7, 0.65)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(WALL_X + WALL_SIZE[0] / 2, 0.0, WALL_SIZE[2] / 2)),
    )
    light: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
    )


@configclass
class WallClimbEnvCfg(DirectRLEnvCfg):
    """Configuration for the Wall Street wall-climbing environment."""

    # env: physics at 200 Hz, policy at 50 Hz
    decimation = 4
    episode_length_s = 12.0
    history_length = 4  # actor sees the last N sensor frames (it has no velocity or position sensor)
    action_space = 4
    observation_space = 80  # actor size; recomputed by the env from the sensor switches below
    state_space = 36  # critic (privileged) observation size

    # a PresetCfg is passed where a PhysicsCfg is expected: Isaac Lab picks the preset (default / physx / ...) when the
    # task is resolved, the same pattern as its own tasks. The type checker can't see that, hence the ignore.
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 200, render_interval=decimation, physics=WallClimbPhysicsCfg()  # pyright: ignore[reportArgumentType]
    )
    scene: WallClimbSceneCfg = WallClimbSceneCfg(num_envs=4096, env_spacing=4.0, replicate_physics=True)

    # ---- robot interface (names must match the URDF) ----
    tilt_joint_names = ["front_tilt", "rear_tilt"]
    wheel_joint_names = ["wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr"]
    wheel_body_names = ["wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr"]
    prop_body_names = ["front_prop", "rear_prop"]
    steer_joint_names = ["steer_fl", "steer_fr"]  # held straight in this task
    wheel_radius = WHEEL_RADIUS  # [m]
    wheel_drop = WHEEL_DROP  # [m] wheel centres below the body origin
    ride_height = RIDE_HEIGHT  # [m] body origin to the floor/wall when resting on the wheels
    tilt_limit = TILT_LIMIT  # [rad] servo range is +/- this, 0 = prop pushes straight into the surface

    # ---- propulsion (values and sources in wall_street_rl/assets/wall_street.py) ----
    thrust_max = THRUST_MAX  # [N] per propeller
    thrust_time_constant = THRUST_TIME_CONSTANT  # [s]
    prop_torque_coeff = PROP_TORQUE_COEFF  # [m]
    min_thrust_for_tilt = 0.05  # below this |action vector| the tilt target is left unchanged

    # ---- sensors: REPLACE WITH DATASHEET VALUES ----
    # two forward-facing IR sensors at the front edge of the chassis (body frame, metres). The real robot has none yet:
    # PLACEHOLDER mounting at the CAD chassis front (0.284 m = half of the 0.568 m frame), 8 cm either side of centre.
    ir_positions = ((0.284, 0.08, 0.0), (0.284, -0.08, 0.0))
    ir_range = (0.03, 0.8)  # [m] min/max range. PLACEHOLDER (Sharp-style IR); a ToF sensor would be ~(0.03, 4.0)
    ir_noise_std = 0.01  # [m]
    gyro_noise_std = 0.02  # [rad/s]  ICM-45686 + vibration
    gravity_noise_std = 0.02  # [-]    error of the attitude (gravity direction) estimate
    accel_noise_std = 0.05  # [g]    ICM-45686 accelerometer + prop vibration

    # ---- what the policy (actor) may see ----
    use_accelerometer = True  # the ICM-45686 has one
    use_wheel_encoders = False  # NOT on the robot yet: encoders on the free wheels (hardware upgrade option)
    encoder_noise_std = 0.05  # [rad/s]
    privileged_actor = False  # True = actor sees the full simulator state (diagnostic upper bound, not deployable)

    # ---- task ----
    wall_x = WALL_X
    wall_top = 2.6  # [m] climb target height (just below the top of the 3 m wall)
    # floor / on wall climbing / on wall holding / mid-flip (curriculum); shorter tuples leave the later modes at 0
    start_mode_probs: tuple[float, ...] = (0.35, 0.2, 0.2, 0.25)
    mid_flip_pitch_deg = (20.0, 70.0)  # mid-flip starts: nose already pitched up by this much, front wheels on the wall
    wheel_x_offset = WHEEL_X  # [m] front/rear axle distance from the chassis centre
    floor_start_distance = (0.45, 1.3)  # [m] robot centre to the wall face (front wheels reach 0.34 m)
    wall_start_height = (0.45, 1.5)  # [m] robot centre (lower wheels reach 0.34 m below it)
    hold_height = (0.6, 2.0)  # [m] height at which the "hold" command is issued during an episode
    contact_tolerance = 0.015  # [m] wheel counts as touching a surface within this gap
    airborne_time_limit = 0.3  # [s] terminate if no wheel touches floor or wall for this long (no flying)
    terminate_on_prop_strike = True  # end the episode if the propeller side of the robot faces the wall
    wall_start_push_angle = 55.0  # [deg] wall starts begin mid-climb: props pushing up+in, thrust ~ supporting weight
    # Orientation on the wall. "nose_up" = body +x . world z: +1 = front points up the wall (correct flip),
    # -1 = front points down the wall (robot is upside down / climbed tail-first).
    wall_upright_min = 0.7  # wheels on the wall only count as "on the wall" if nose_up > this (within ~45 deg)
    terminate_on_wrong_way = True  # end the episode if the robot is at the wall nose-down
    wrong_way_threshold = -0.5  # nose_up below this at the wall = wrong-way (upside-down) flip
    # Staying on the wall: once the robot has been on the wall (nose up), losing ALL wheel contact with the wall for
    # longer than this ends the episode (fell / slid / rolled back off). Short gaps are allowed for wheel bounces.
    terminate_on_wall_detach = True
    wall_detach_time_limit = 0.25  # [s]
    # Stopping at the commanded height: climbing more than this above it ends the episode (penalty), so the robot
    # can't score by racing past the hold height or off the top of the wall.
    terminate_on_overshoot = True
    overshoot_margin = 0.3  # [m]
    # The flip phase starts once the mean IR reading drops below this ("distance basically 0"). With the IR sensors
    # 0.284 m ahead of the chassis centre and the front wheels reaching 0.34 m, wheels-on-the-wall reads ~0.056 m.
    flip_ir_distance = 0.09  # [m]

    # ---- rewards ----
    # Phase 1, approach (on the floor, IR not yet ~0): drive square to the wall with the chassis level.
    rew_progress = 10.0  # climb mode: per metre closed toward the wall / up the wall
    rew_ir_align = 0.5  # both IR beams on the wall and reading the SAME distance: exp(-|ir_l - ir_r| / scale), per s
    ir_align_scale = 0.02  # [m] IR difference at which ir_align has dropped to 37%
    rew_approach_level = -1.0  # IMU pitch^2 [rad^2] while approaching, per second (no wheelies before the wall)
    # Phase 2, flip (latched once IR ~0): IMU pitch 0 -> 90 deg. Paid per degree gained, charged per degree lost,
    # so a complete 0 -> 90 deg flip earns exactly this much and rocking up and down earns nothing.
    rew_flip_pitch = 5.0
    # Landing (still phase 2): paid as the rear wheels close the gap to the wall (one wheelbase -> 0), charged if it
    # reopens, so a complete landing earns exactly this much.
    rew_land = 5.0
    rew_over_rotate = -5.0  # per second, x how far the nose has tipped back past vertical (sin of the angle)
    # Phase 3, on the wall (nose up)
    rew_wall_contact = 1.0  # all four wheels on the wall AND nose up, per second
    # anti-wobble: these only apply while ON the wall (nose up), so they don't fight the fast rotation of the flip
    rew_wall_ang_vel = -0.3  # on the wall: squared body angular velocity [rad/s]^2, per second (rocking/spinning)
    rew_wall_action_rate = -0.3  # on the wall: squared action change, per second (twitchy props/servos)
    rew_wall_straight = 1.0  # on the wall: exp(-(1 - nose_up) / 0.02), per second (pointing straight up the wall)
    rew_hold_still = 3.0  # hold mode: exp(-|v|^2 / 0.02), per second
    rew_hold_position = 2.0  # hold mode: exp(-|z - z_hold| / 0.05), per second
    rew_thrust = -0.2  # mean squared normalised thrust, per second
    rew_action_rate = -0.05  # squared action change, per second
    rew_ang_vel = -0.02  # squared body angular velocity, per second
    rew_terminated = -3.0  # once, when the robot falls / flips / flies / leaves the arena

    def __post_init__(self) -> None:
        """Set the viewer camera."""
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(-2.5, -3.0, 2.0), lookat=(WALL_X, 0.0, 0.8))
