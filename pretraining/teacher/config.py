"""SI units, except fields explicitly named deg."""

from dataclasses import dataclass, field
from pathlib import Path
import math


@dataclass
class Config:
    urdf: str = str(Path.home() / "simplified_wall_street_urdf/assembly_5/urdf/assembly_5.urdf")
    results: str = "/work/pi_ml_olin_edu/prem/vertigo_runs"
    mass: float = 4.0  # physical; null preserves source
    model_mass: float = 4.0
    length: float = 0.6
    distance: float = 0.22
    inertia: float = 0.15
    com_height: float = 0.0  # above the axle line in the chassis frame
    prop_height: float = 0.0  # hub height above that same line
    gravity: float = 9.81
    thrust: float = 24.525
    thrust_max: float = 24.525
    kp: float = 4.0
    kd: float = 4.0
    target: float = math.pi / 2
    min_wall: float = 2.0
    min_floor: float = 2.0
    variable_thrust: bool = False
    physics_hz: int = 1000
    control_hz: int = 100
    render_hz: int = 30
    duration: float = 5.0
    initial_deg: float = 5.0
    initial_rate: float = 0.0
    wheel_inertia_scale: float = 1.0
    wheel_radius: float = 0.127
    wheel_width: float = 0.0127
    wheel_center_x: float = 0.03175
    hub: list = field(default_factory=lambda: [[0.18073, 0.0, 0.0], [0.18073, 0.0, 0.0]])
    neutral_alpha: list = field(default_factory=lambda: [math.pi / 2, math.pi / 2])
    wheel_friction: float = 0.0
    wheel_damping: float = 0.0
    floor_mu: list = field(default_factory=lambda: [0.8, 0.65])
    wall_mu: list = field(default_factory=lambda: [0.8, 0.65])
    tire_mu: list = field(default_factory=lambda: [0.8, 0.65])
    alpha_limits: list = field(default_factory=lambda: [-math.pi, math.pi])
    servo_rate: float = 1000.0
    servo_accel: float = 1e7
    servo_k: float = 300.0
    servo_d: float = 8.0
    servo_torque: float = 100.0
    thrust_tau: float = 0.0
    latency: float = 0.0
    reaction_arm: list = field(default_factory=lambda: [0.0, 0.0])
    sensor_delay: float = 0.0
    filter_tau: float = 0.0
    noise: list = field(default_factory=lambda: [0.0, 0.0])
    seed: int = 17
    com_shift: list = field(default_factory=lambda: [0.0, 0.0, 0.0])  # chassis link only
    inertia_scale: float = 1.0
    disturbance: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    disturbance_start: float = 0.35
    disturbance_end: float = 0.45
    plane_limit_deg: float = 5.0
    success_angle_deg: float = 1.0
    success_rate: float = 0.1
    contact_epsilon: float = 0.001
    preload: float = 0.00005
    initial_clearance: float = 0.0
    wall_gap: float = 0.0
    mode: str = "control"
    fixed_alpha: list = field(default_factory=lambda: [0.0, 0.0])
    switch_time: float = 1e9
    switched_alpha: list = field(default_factory=lambda: [0.0, 0.0])
    fixed_force: list = field(default_factory=lambda: [24.525, 24.525])
    realistic: dict = field(
        default_factory=lambda: dict(
            servo_k=8.0,
            servo_d=0.5,
            servo_torque=1.2,
            servo_rate=4.0,
            servo_accel=30.0,
            thrust_tau=0.08,
            latency=0.02,
            sensor_delay=0.01,
            filter_tau=0.015,
            noise=[0.003, 0.015],
            wheel_friction=0.001,
            wheel_damping=0.0005,
        )
    )
    gui: bool = False
