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

# robot
WALL_STREET_USD_PATH = Path(__file__).resolve().parent / "robot.usda"
TILT_JOINTS = ["front_tilt", "rear_tilt"]
WHEEL_JOINTS = ["wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr"]
PROP_BODIES = ["front_prop", "rear_prop"]
STEER_JOINTS = ["steer_fl", "steer_fr"]

# Must match the values used to build robot.usda.
WHEEL_RADIUS = 0.1003  # [m]
WHEEL_DROP = 0.055  # [m] wheel centres below the chassis centre
WHEEL_X = 0.240  # [m] axle distance from the chassis centre
RIDE_HEIGHT = WHEEL_RADIUS + WHEEL_DROP  # [m] chassis centre to the surface
TILT_LIMIT = 2.618  # [rad] +/-150 deg
STEER_LIMIT = 0.6109  # [rad] +/-35 deg (placeholder)
SERVO_TORQUE = 2.47  # [N m] goBILDA servo stall torque
SERVO_SPEED = 6.28  # [rad/s] goBILDA servo no-load speed

# Propellers: 10.5x5 props on a 6S LiPo.
THRUST_MAX = 25.2  # [N] per prop, measured
THRUST_TIME_CONSTANT = 0.08  # [s] spin-up lag (estimate)
PROP_TORQUE_COEFF = 0.017  # [m] yaw torque per N of thrust (estimate)

# Friction is a deliberately low estimate. MuJoCo uses the larger value of the two surfaces in contact.
ROBOT_MATERIAL = sim_utils.RigidBodyMaterialCfg(static_friction=0.4, dynamic_friction=0.4, restitution=0.0)

WALL_STREET_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(WALL_STREET_USD_PATH),
        physics_material=ROBOT_MATERIAL,
        rigid_props=[
            sim_utils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True),
            PhysxRigidBodyCfg(
                max_linear_velocity=100.0,
                max_angular_velocity=math.degrees(100.0),  # 100 rad/s (PhysX reads deg/s)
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
        # Tilt servos, one per propeller
        "tilt_servos": ImplicitActuatorCfg(
            joint_names_expr=TILT_JOINTS,
            joint_effort_limit=SERVO_TORQUE,
            joint_velocity_limit=SERVO_SPEED,
            stiffness=20.0,
            damping=1.0,
        ),
        # Front-wheel steering (servo not chosen yet)
        "steering": ImplicitActuatorCfg(
            joint_names_expr=STEER_JOINTS,
            joint_effort_limit=10.0,
            joint_velocity_limit=6.0,
            stiffness=20.0,
            damping=1.0,
        ),
        # Free-rolling wheels with slight bearing friction
        "wheels": ImplicitActuatorCfg(
            joint_names_expr=WHEEL_JOINTS,
            joint_effort_limit=0.01,
            stiffness=0.0,
            damping=0.002,
        ),
    },
)
"""Wall Street robot: 4 free-rolling wheels (front pair steers +/-35 deg) + 2 propellers on +/-150 deg tilt joints."""

# task
WALL_X = 1.0
"""x position [m] of the wall face, relative to each environment origin."""

WALL_SIZE = (0.2, 2.0, 3.0)
"""Wall box size [m] (thickness, width, height)."""

# Friction estimates (see ROBOT_MATERIAL).
WALL_MATERIAL = sim_utils.RigidBodyMaterialCfg(static_friction=0.4, dynamic_friction=0.4, restitution=0.0)
"""Painted drywall."""

FLOOR_MATERIAL = sim_utils.RigidBodyMaterialCfg(static_friction=0.4, dynamic_friction=0.4, restitution=0.0)
"""Carpet. Rolling resistance of the wheels sinking into the pile is not modelled."""


PHYSICS = NewtonCfg(
    solver_cfg=MJWarpSolverCfg(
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
    # A box instead of GroundPlaneCfg, which downloads from NVIDIA's servers and can fail on the cluster.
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

    # Physics at 200 Hz, policy at 50 Hz
    decimation = 4
    episode_length_s = 12.0
    history_length = 4  # Actor sees the last 4 sensor frames
    action_space = 4
    observation_space = 80  # Recomputed from the sensor settings
    state_space = 36  # Critic observation size

    sim: SimulationCfg = SimulationCfg(dt=1 / 200, render_interval=decimation, physics=PHYSICS)
    scene: WallClimbSceneCfg = WallClimbSceneCfg(num_envs=4096, env_spacing=4.0, replicate_physics=True)

    # Robot
    tilt_joint_names = ["front_tilt", "rear_tilt"]
    wheel_joint_names = ["wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr"]
    wheel_body_names = ["wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr"]
    prop_body_names = ["front_prop", "rear_prop"]
    steer_joint_names = ["steer_fl", "steer_fr"]
    wheel_radius = WHEEL_RADIUS
    wheel_drop = WHEEL_DROP
    ride_height = RIDE_HEIGHT
    tilt_limit = TILT_LIMIT  # [rad] 0 = prop pushes straight into the surface

    # Propulsion
    thrust_max = THRUST_MAX
    thrust_time_constant = THRUST_TIME_CONSTANT
    prop_torque_coeff = PROP_TORQUE_COEFF
    min_thrust_for_tilt = 0.05  # Below this, the servo holds its angle

    # Sensors (IR values are placeholders)
    ir_positions = ((0.284, 0.08, 0.0), (0.284, -0.08, 0.0))  # [m] front of the chassis
    ir_range = (0.03, 0.8)  # [m]
    ir_noise_std = 0.01  # [m]
    gyro_noise_std = 0.02  # [rad/s]
    gravity_noise_std = 0.02  # [-]
    accel_noise_std = 0.05  # [g]

    # What the policy can see
    use_accelerometer = True
    use_wheel_encoders = False  # Not on the robot yet
    encoder_noise_std = 0.05  # [rad/s]
    privileged_actor = False  # True = actor sees the full sim state (debugging only)

    # Task
    wall_x = WALL_X
    wall_top = 2.6  # [m] climb target height
    # Floor / wall climbing / wall holding / mid-flip
    start_mode_probs: tuple[float, ...] = (0.35, 0.2, 0.2, 0.25)
    mid_flip_pitch_deg = (20.0, 70.0)  # [deg]
    wheel_x_offset = WHEEL_X
    floor_start_distance = (0.45, 1.3)  # [m] robot centre to the wall
    wall_start_height = (0.45, 1.5)  # [m]
    hold_height = (0.6, 2.0)  # [m] height where the hold command is given
    contact_tolerance = 0.015  # [m]
    airborne_time_limit = 0.3  # [s] time in the air before the episode ends
    terminate_on_prop_strike = True
    wall_start_push_angle = 55.0  # [deg] prop angle for wall starts
    # nose_up: +1 = front points up the wall, -1 = upside down.
    wall_upright_min = 0.7  # nose_up needed to count as on the wall
    terminate_on_wrong_way = True
    wrong_way_threshold = -0.5  # nose_up below this = wrong-way flip
    # Episode ends if the robot loses wall contact for longer than this.
    terminate_on_wall_detach = True
    wall_detach_time_limit = 0.25  # [s]
    # Episode ends if the robot climbs this far past the commanded height.
    terminate_on_overshoot = True
    overshoot_margin = 0.3  # [m]
    # Flip phase starts when the mean IR reading drops below this.
    flip_ir_distance = 0.09  # [m]

    # ---- Rewards (most are per second) ----
    # Phase 1, approach
    rew_progress = 10.0  # Per metre toward the wall or up it
    rew_ir_align = 0.5  # Both IR beams reading the same distance (square to the wall)
    ir_align_scale = 0.02  # [m]
    rew_approach_level = -1.0  # Pitching up before reaching the wall
    # Phase 2, flip: paid per degree of pitch gained, charged per degree lost
    rew_flip_pitch = 5.0
    rew_land = 5.0  # Rear wheels reaching the wall
    rew_over_rotate = -5.0  # Tipping back past vertical
    # Phase 3, on the wall
    rew_wall_contact = 1.0  # All four wheels on the wall, nose up
    rew_wall_ang_vel = -0.3  # Wobbling
    rew_wall_action_rate = -0.3  # Twitchy commands
    rew_wall_straight = 1.0  # Pointing straight up the wall
    rew_hold_still = 3.0  # Not moving while holding
    rew_hold_position = 2.0  # Staying at the hold height
    # All phases
    rew_thrust = -0.2  # Thrust used
    rew_action_rate = -0.05  # Twitchy commands
    rew_ang_vel = -0.02  # Spinning
    rew_terminated = -3.0  # Once, when an episode ends early

    def __post_init__(self) -> None:
        """Set the viewer camera."""
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(-2.5, -3.0, 2.0), lookat=(WALL_X, 0.0, 0.8))


# PPO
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
