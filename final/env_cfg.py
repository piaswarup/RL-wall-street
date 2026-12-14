"""Settings for the Wall Street wall-climbing task: robot, scene, timing, sensors, start modes, rewards, PPO.

Copied from the repo's existing task (src/wall_street_rl/tasks/wall_climb_direct/config/wall_street/env_cfg.py,
src/wall_street_rl/assets/wall_street.py and agents/rsl_rl_ppo_cfg.py). Changes: Newton/MuJoCo physics is set directly
(no PhysX presets), the robot loads robot.usda next to this file, and a wheel contact-force sensor is added.
"""

from __future__ import annotations

import math
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass, replace
from isaaclab.visualizers import VisualizerCfg
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

# ---------------------------------------------------------------------------------------------------- robot
WALL_STREET_USD_PATH = Path(__file__).resolve().parent / "robot.usda"
TILT_JOINTS = ["front_tilt", "rear_tilt"]
WHEEL_JOINTS = ["wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr"]
PROP_BODIES = ["front_prop", "rear_prop"]
STEER_JOINTS = ["steer_fl", "steer_fr"]  # front wheels, steered together

# must match scripts/make_wall_street_urdf.py
WHEEL_RADIUS = 0.1003  # [m] 7.9 in diameter
WHEEL_DROP = 0.055  # [m] wheel centres sit this far below the chassis centre (body origin)
WHEEL_X = 0.240  # [m] front/rear axle distance from the chassis centre
RIDE_HEIGHT = WHEEL_RADIUS + WHEEL_DROP  # [m] body origin to the surface when resting on the wheels
TILT_LIMIT = 2.618  # [rad] +/-150 deg (300 deg servo range)
STEER_LIMIT = 0.6109  # [rad] +/-35 deg front-wheel steering (PLACEHOLDER until the steering CAD is integrated)
SERVO_TORQUE = 2.47  # [N m] goBILDA 25-2 stall torque at 7.4 V
SERVO_SPEED = 6.28  # [rad/s] goBILDA 25-2 no-load speed at 7.4 V (60 RPM)

# propulsion: 10.5x5 props on 6S LiPo (shared by every task)
THRUST_MAX = 25.2  # [N] per prop: measured 2.57 kgf at 1600 us = the 40 A current limit (thrust_vs_pwm_dec01_ramp_up.csv)
THRUST_TIME_CONSTANT = 0.08  # [s] first-order spin-up lag. ESTIMATE for ~10 in props (not measured)
PROP_TORQUE_COEFF = 0.017  # [m] reaction (yaw) torque per Newton of thrust, typical 10x5 prop; props counter-rotate

# Rubber-band tyres. Newton/MuJoCo uses the LARGER friction of the two touching bodies, so the robot's own value
# must not exceed the surfaces' (env_cfg.py), or it would override them. 0.4 = deliberately conservative.
ROBOT_MATERIAL = sim_utils.RigidBodyMaterialCfg(static_friction=0.4, dynamic_friction=0.4, restitution=0.0)

WALL_STREET_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(WALL_STREET_USD_PATH),
        physics_material=ROBOT_MATERIAL,
        rigid_props=[
            sim_utils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True),
            PhysxRigidBodyCfg(
                max_linear_velocity=100.0,
                max_angular_velocity=math.degrees(100.0),  # 100 rad/s; PhysX takes deg/s (100 deg/s jams the wheels)
                max_depenetration_velocity=10.0,
                enable_gyroscopic_forces=True,
            ),
        ],
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=1,
            ),
            NewtonArticulationCfg(self_collision_enabled=False),
        ],
    ),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, RIDE_HEIGHT + 0.002), joint_pos={".*": 0.0}),
    actuators={
        # position-controlled tilt servos, 300 deg range (one per propeller, axis = body Y)
        "tilt_servos": ImplicitActuatorCfg(
            joint_names_expr=TILT_JOINTS,
            joint_effort_limit=SERVO_TORQUE,
            joint_velocity_limit=SERVO_SPEED,
            stiffness=20.0,
            damping=1.0,
        ),
        # front-wheel steering: position-controlled, servo assumed strong enough (not chosen yet)
        "steering": ImplicitActuatorCfg(
            joint_names_expr=STEER_JOINTS,
            joint_effort_limit=10.0,
            joint_velocity_limit=6.0,
            stiffness=20.0,
            damping=1.0,
        ),
        # free-rolling wheels: no motor, just a little bearing friction
        "wheels": ImplicitActuatorCfg(
            joint_names_expr=WHEEL_JOINTS,
            joint_effort_limit=0.01,
            stiffness=0.0,
            damping=0.002,
        ),
    },
)
"""Wall Street robot: 4 free-rolling wheels (front pair steers +/-35 deg) + 2 propellers on +/-150 deg tilt joints."""

# ---------------------------------------------------------------------------------------------------- task
WALL_X = 1.0
"""x position [m] of the wall face, relative to each environment origin."""

WALL_SIZE = (0.2, 2.0, 3.0)
"""Wall box size [m] (thickness, width, height)."""

# Friction vs the robot's rubber-band tyres (the robot's own material is ROBOT_MATERIAL above).
# Newton/MuJoCo uses the LARGER of the two values in contact. Deliberately conservative (low) estimates.
# (MuJoCo has a single friction coefficient: only dynamic_friction is used by the default Newton backend.)
WALL_MATERIAL = sim_utils.RigidBodyMaterialCfg(static_friction=0.4, dynamic_friction=0.4, restitution=0.0)
"""Painted drywall."""

FLOOR_MATERIAL = sim_utils.RigidBodyMaterialCfg(static_friction=0.4, dynamic_friction=0.4, restitution=0.0)
"""Carpet. Rolling resistance of the wheels sinking into the pile is not modelled."""


PHYSICS = NewtonCfg(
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
"""Newton/MuJoCo-Warp physics (the existing task's default preset)."""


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

    sim: SimulationCfg = SimulationCfg(dt=1 / 200, render_interval=decimation, physics=PHYSICS)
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

    # ---- propulsion (values and sources in the robot section above) ----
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


# ---------------------------------------------------------------------------------------------------- PPO
@configclass
class PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 1500
    save_interval = 100
    experiment_name = "wall_street_wall_climb"
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    clip_actions = 1.0
    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.8),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
