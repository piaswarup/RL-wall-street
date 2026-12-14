"""Wall Street wall-climbing task: drive to the wall, flip onto it, climb, hold. Logic for each step.

Copied unchanged from the repo's existing task (src/wall_street_rl/tasks/wall_climb_direct/config/wall_street/env.py)
plus the propeller model it uses (src/wall_street_rl/propulsion.py).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import torch

from isaaclab.envs import DirectRLEnv
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_from_euler_xyz, sample_uniform

if TYPE_CHECKING:
    from env_cfg import WallClimbEnvCfg

class PropellerModel:
    """Turns per-prop force commands into servo targets and lagged thrust, and applies the thrust to the robot."""

    def __init__(self, robot, cfg, num_envs: int, physics_dt: float, device):
        """``cfg`` needs: tilt_joint_names, prop_body_names, tilt_limit, thrust_max, thrust_time_constant,
        prop_torque_coeff, min_thrust_for_tilt."""
        self.robot = robot
        self.cfg = cfg
        tilt_ids, _ = robot.find_joints(cfg.tilt_joint_names, preserve_order=True)
        prop_ids, _ = robot.find_bodies(cfg.prop_body_names, preserve_order=True)
        self.tilt_ids = torch.tensor(tilt_ids, device=device)
        self.prop_ids = torch.tensor(prop_ids, device=device)
        self.tilt_target = torch.zeros(num_envs, 2, device=device)
        self.thrust_cmd = torch.zeros(num_envs, 2, device=device)
        self.thrust = torch.zeros(num_envs, 2, device=device)  # actual (lagged) thrust [N]
        self._forces = torch.zeros(num_envs, 2, 3, device=device)
        self._torques = torch.zeros(num_envs, 2, 3, device=device)
        self._spin_dir = torch.tensor([1.0, -1.0], device=device)  # counter-rotating props
        self._alpha = min(1.0, physics_dt / cfg.thrust_time_constant)

    def set_command(self, prop_actions: torch.Tensor) -> None:
        """prop_actions: (N, 4) = [front_fx, front_fz, rear_fx, rear_fz], already clamped to [-1, 1]."""
        vec = prop_actions.view(-1, 2, 2)
        mag = torch.linalg.norm(vec, dim=-1).clamp(max=1.0)
        # the force on the robot points along -prop_z = -(sin t, cos t) in body (x, z)  =>  t = atan2(-fx, -fz)
        desired = torch.atan2(-vec[..., 0], -vec[..., 1])
        # the servo cannot turn all the way round: directions in the dead zone go to the nearest end of the range
        target = desired.clamp(-self.cfg.tilt_limit, self.cfg.tilt_limit)
        steer = mag > self.cfg.min_thrust_for_tilt  # nearly zero thrust: leave the servo where it is
        self.tilt_target.copy_(torch.where(steer, target, self.tilt_target))
        self.thrust_cmd = mag * self.cfg.thrust_max

    def apply(self) -> None:
        """Call once per physics step: drive the servos, advance the thrust lag and apply the prop wrenches."""
        self.robot.actuators.target_command.set_position_index(value=self.tilt_target, joint_ids=self.tilt_ids)
        self.thrust += self._alpha * (self.thrust_cmd - self.thrust)
        self._forces[..., 2] = -self.thrust
        self._torques[..., 2] = self.cfg.prop_torque_coeff * self.thrust * self._spin_dir
        self.robot.permanent_wrench_composer.set_forces_and_torques_index(
            forces=self._forces, torques=self._torques, body_ids=self.prop_ids, is_global=False
        )


# robot on the wall: rotated -90 deg about world Y, so body +x points up and the belly faces the wall
_ON_WALL_QUAT_XYZW = (0.0, -math.sqrt(0.5), 0.0, math.sqrt(0.5))

FLOOR, WALL_CLIMB, WALL_HOLD, MID_FLIP = 0, 1, 2, 3
NUM_ACTIONS = 4  # [front_fx, front_fz, rear_fx, rear_fz]; must match WallClimbEnvCfg.action_space
GRAVITY = 9.81


def actor_frame_dim(cfg: WallClimbEnvCfg) -> int:
    """gyro 3 + gravity 3 + IR 2 + command 1 + tilt command sin/cos 4 + last action 4 (+ accel 3) (+ encoders 4)."""
    return 17 + 3 * cfg.use_accelerometer + 4 * cfg.use_wheel_encoders


class WallClimbEnv(DirectRLEnv):
    """Drive to a wall, flip onto it, climb, and hold when commanded, using two tilting propellers.

    Action (4, each in [-1, 1]): the force each propeller should put on the robot, in the body x-z plane
        [front_fx, front_fz, rear_fx, rear_fz]
    -> tilt target = direction, clamped to the servo range (+/- tilt_limit around "push into the surface"; pushing
    straight away from the surface is out of reach), thrust = |vector| * thrust_max (one-way only).

    Thrust is applied along each propeller link's local -Z axis (the props blow air along +Z, away from the robot).
    """

    cfg: WallClimbEnvCfg

    def __init__(self, cfg: WallClimbEnvCfg, render_mode: str | None = None, **kwargs):
        # actor observation size follows the sensor switches (they may be changed from the command line)
        cfg.observation_space = cfg.state_space if cfg.privileged_actor else actor_frame_dim(cfg) * cfg.history_length
        super().__init__(cfg, render_mode, **kwargs)

        self.robot = self.scene["robot"]
        wheel_body_ids, _ = self.robot.find_bodies(self.cfg.wheel_body_names, preserve_order=True)
        wheel_joint_ids, _ = self.robot.find_joints(self.cfg.wheel_joint_names, preserve_order=True)
        self._wheel_joint_ids = torch.tensor(wheel_joint_ids, device=self.device)
        self._wheel_body_ids = torch.tensor(wheel_body_ids, device=self.device)
        # front-wheel steering is locked straight in this task
        steer_ids, _ = self.robot.find_joints(self.cfg.steer_joint_names, preserve_order=True)
        self._steer_ids = torch.tensor(steer_ids, device=self.device)
        self._steer_zero = torch.zeros(self.num_envs, len(steer_ids), device=self.device)
        self._weight = float(self.robot.data.body_mass.torch[0].sum()) * GRAVITY  # [N]
        self._unit_z = torch.tensor([0.0, 0.0, 1.0], device=self.device).expand(self.num_envs, 3)
        self._unit_x = torch.tensor([1.0, 0.0, 0.0], device=self.device).expand(self.num_envs, 3)
        self._prop_strike = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._wrong_way = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.nose_up = torch.zeros(self.num_envs, device=self.device)  # body +x . world z
        self.near_wall = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.on_wall_upright = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # IMU pitch [rad]: 0 = flat on the floor, +pi/2 = nose straight up (on the wall); from the gravity direction
        self.pitch = torch.zeros(self.num_envs, device=self.device)
        self.prev_pitch = torch.zeros(self.num_envs, device=self.device)
        # landing: rear-wheel gap to the wall, and how far the nose has tipped back past vertical (away from the wall)
        self.rear_gap = torch.zeros(self.num_envs, device=self.device)
        self.prev_rear_gap = torch.zeros(self.num_envs, device=self.device)
        self._gap_needs_init = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self.past_vertical = torch.zeros(self.num_envs, device=self.device)
        # flip phase: latched once the IR sensors read ~0 (front at the wall). It stays on because the IR beams tilt
        # up off the wall as the nose rises, so the IR reading alone can't keep it on during the flip.
        self.flip_phase = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        n, dev = self.num_envs, self.device
        self.actions = torch.zeros(n, NUM_ACTIONS, device=dev)
        self.prev_actions = torch.zeros_like(self.actions)
        self.props = PropellerModel(self.robot, self.cfg, n, self.physics_dt, dev)
        self._tilt_ids = self.props.tilt_ids
        self.tilt_target = self.props.tilt_target  # same tensors: in-place writes below go to the model
        self.thrust = self.props.thrust  # actual (lagged) thrust [N]

        self._ir_pos_b = torch.tensor(self.cfg.ir_positions, device=dev)  # (2, 3)
        self.ir_dist = torch.full((n, 2), self.cfg.ir_range[1], device=dev)
        self._obs_history = torch.zeros(n, self.cfg.history_length, actor_frame_dim(self.cfg), device=dev)
        self._prev_lin_vel_w = torch.zeros(n, 3, device=dev)
        self._history_needs_fill = torch.ones(n, dtype=torch.bool, device=dev)

        # task state
        self.command = torch.zeros(n, device=dev)  # 0 = climb, 1 = hold
        self._command_prev = torch.zeros(n, device=dev)
        self.hold_height = torch.zeros(n, device=dev)
        self.z_hold = torch.zeros(n, device=dev)  # height where holding started
        self.start_mode = torch.zeros(n, dtype=torch.long, device=dev)
        self.climb_target_w = torch.zeros(n, 3, device=dev)
        self.prev_dist = torch.zeros(n, device=dev)
        self._dist = torch.zeros(n, device=dev)
        self.max_height = torch.zeros(n, device=dev)
        self.airborne_time = torch.zeros(n, device=dev)
        self.ever_on_wall = torch.zeros(n, dtype=torch.bool, device=dev)
        self.off_wall_time = torch.zeros(n, device=dev)  # [s] time with no wheel on the wall since first getting on it
        self._fell_off_wall = torch.zeros(n, dtype=torch.bool, device=dev)
        # why each episode ended (filled in by _get_dones; read by the reset logging and by scripts/evaluate_flip.py)
        self._term = {
            k: torch.zeros(n, dtype=torch.bool, device=dev)
            for k in ("flying", "fell", "upside_down", "prop_strike", "wrong_way", "fell_off_wall", "overshoot",
                      "out_of_bounds")
        }
        self.wheels_on_floor = torch.zeros(n, 4, dtype=torch.bool, device=dev)
        self.wheels_on_wall = torch.zeros(n, 4, dtype=torch.bool, device=dev)
        self.last_episode_success = torch.zeros(n, dtype=torch.bool, device=dev)
        self.last_episode_on_wall = torch.zeros(n, dtype=torch.bool, device=dev)
        self.last_episode_hold_issued = torch.zeros(n, dtype=torch.bool, device=dev)

        self._episode_sums = {
            key: torch.zeros(n, device=dev)
            for key in ("progress", "ir_align", "approach_level", "flip_pitch", "land", "over_rotate", "wall_contact",
                        "wall_ang_vel",
                        "wall_action_rate", "wall_straight", "hold_still", "hold_position", "thrust", "action_rate",
                        "ang_vel", "terminated")
        }

    # ------------------------------------------------------------------ actions

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.prev_actions.copy_(self.actions)
        self.actions.copy_(actions.clamp(-1.0, 1.0))
        self.props.set_command(self.actions)

    def _apply_action(self) -> None:
        self.props.apply()
        if len(self._steer_ids):
            self.robot.actuators.target_command.set_position_index(value=self._steer_zero, joint_ids=self._steer_ids)

    # ---------------------------------------------------------------- sensing

    def _update_ir(self) -> None:
        """Ray-cast the two forward IR sensors against the floor (z = 0) and the wall face (x = wall_x)."""
        data = self.robot.data
        quat = data.root_quat_w.torch.unsqueeze(1).expand(-1, 2, -1)
        origin = data.root_pos_w.torch.unsqueeze(1) - self.scene.env_origins.unsqueeze(1)
        origin = origin + quat_apply(quat, self._ir_pos_b.expand(self.num_envs, -1, -1))
        fwd = torch.zeros_like(origin)
        fwd[..., 0] = 1.0
        ray = quat_apply(quat, fwd)
        lo, hi = self.cfg.ir_range
        far = torch.full_like(origin[..., 0], 1e3)
        # wall
        t_wall = (self.cfg.wall_x - origin[..., 0]) / torch.where(ray[..., 0].abs() > 1e-6, ray[..., 0], far)
        hit = origin + t_wall.unsqueeze(-1) * ray
        # the beam must actually point toward the wall (+x): otherwise the `far` placeholder above makes t_wall a tiny
        # positive number and the sensor would read its minimum range ("wall right here") when it can't see the wall
        wall_ok = (
            (ray[..., 0] > 1e-6) & (t_wall > 0) & (hit[..., 2] > 0) & (hit[..., 2] < 3.0) & (hit[..., 1].abs() < 1.0)
        )
        # floor: same guard, the beam must point down. (Bug fix: without it, a level robot's horizontal beam gave
        # t_floor = z / 1000 > 0, so both IR sensors read their 3 cm minimum everywhere on the floor.)
        t_floor = -origin[..., 2] / torch.where(ray[..., 2] < -1e-6, ray[..., 2], -far)
        floor_ok = (ray[..., 2] < -1e-6) & (t_floor > 0)
        dist = torch.minimum(torch.where(wall_ok, t_wall, far), torch.where(floor_ok, t_floor, far))
        self.ir_dist.copy_(dist.clamp(lo, hi))

    def _update_contacts(self) -> None:
        wheel_pos = self.robot.data.body_pos_w.torch[:, self._wheel_body_ids] - self.scene.env_origins.unsqueeze(1)
        r, tol = self.cfg.wheel_radius, self.cfg.contact_tolerance
        self.wheels_on_floor.copy_(wheel_pos[..., 2] < r + tol)
        self.wheels_on_wall.copy_(wheel_pos[..., 0] > self.cfg.wall_x - r - tol)
        # landing progress: gap between the REAR wheels and the wall, clamped to the flip itself (about one wheelbase
        # when the front wheels first touch, 0 once landed). Wheel order is fl, fr, rl, rr.
        gap = (self.cfg.wall_x - r - wheel_pos[:, 2:, 0]).mean(dim=-1)
        self.rear_gap.copy_(gap.clamp(0.0, 2 * self.cfg.wheel_x_offset))
        # after a reset, start from the real simulated gap so no episode begins with free landing reward
        self.prev_rear_gap.copy_(torch.where(self._gap_needs_init, self.rear_gap, self.prev_rear_gap))
        self._gap_needs_init[:] = False

    # ------------------------------------------------------------- observations

    def _get_observations(self) -> dict:
        data = self.robot.data
        self._update_ir()
        gyro = data.root_ang_vel_b.torch + self.cfg.gyro_noise_std * torch.randn(self.num_envs, 3, device=self.device)
        gravity = data.projected_gravity_b.torch + self.cfg.gravity_noise_std * torch.randn(
            self.num_envs, 3, device=self.device
        )
        ir = self.ir_dist + self.cfg.ir_noise_std * torch.randn_like(self.ir_dist)
        parts = [
            gyro,  # 3  IMU gyro
            gravity,  # 3  IMU attitude estimate (which way is down, in the robot frame)
            ir,  # 2  front IR distances
            self.command.unsqueeze(-1),  # 1  0 = climb, 1 = hold
            torch.sin(self.tilt_target),  # 2  where the robot told the props to point
            torch.cos(self.tilt_target),  # 2
            self.actions,  # 4
        ]
        lin_vel_w = data.root_lin_vel_w.torch
        if self.cfg.use_accelerometer:
            # accelerometer = specific force (acceleration minus gravity) in the body frame, in g
            accel_w = (lin_vel_w - self._prev_lin_vel_w) / self.step_dt
            accel_w[:, 2] += GRAVITY
            accel_b = quat_apply_inverse(data.root_quat_w.torch, accel_w) / GRAVITY
            parts.append(accel_b + self.cfg.accel_noise_std * torch.randn_like(accel_b))  # 3
        self._prev_lin_vel_w.copy_(lin_vel_w)
        if self.cfg.use_wheel_encoders:
            enc = data.joint_vel.torch[:, self._wheel_joint_ids]
            parts.append(0.05 * (enc + self.cfg.encoder_noise_std * torch.randn_like(enc)))  # 4
        frame = torch.cat(parts, dim=-1)
        # rolling history (oldest first); freshly reset envs get their history filled with the current frame
        fill = self._history_needs_fill
        self._obs_history.copy_(torch.where(
            fill.view(-1, 1, 1),
            frame.unsqueeze(1).expand_as(self._obs_history),
            torch.cat((self._obs_history[:, 1:], frame.unsqueeze(1)), dim=1),
        ))
        self._history_needs_fill[:] = False

        # critic: full simulator state (training only)
        root_pos = data.root_pos_w.torch - self.scene.env_origins
        tilt = data.joint_pos.torch[:, self._tilt_ids]
        critic = torch.cat(
            (
                torch.stack((root_pos[:, 0] - self.cfg.wall_x, root_pos[:, 1], root_pos[:, 2]), dim=-1),  # 3
                data.root_lin_vel_b.torch,  # 3
                data.root_ang_vel_b.torch,  # 3
                data.projected_gravity_b.torch,  # 3
                torch.sin(tilt),  # 2
                torch.cos(tilt),  # 2
                0.1 * data.joint_vel.torch[:, self._tilt_ids],  # 2
                self.thrust / self.cfg.thrust_max,  # 2
                self.command.unsqueeze(-1),  # 1
                (root_pos[:, 2] - torch.where(self.command > 0, self.z_hold, self.hold_height)).unsqueeze(-1),  # 1
                self.wheels_on_floor.float(),  # 4
                self.wheels_on_wall.float(),  # 4
                self.actions,  # 4
                self.ir_dist,  # 2
            ),
            dim=-1,
        )
        actor = critic if self.cfg.privileged_actor else self._obs_history.flatten(1)
        return {"policy": actor, "critic": critic}

    # ------------------------------------------------------------ dones/rewards

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        data = self.robot.data
        root_pos = data.root_pos_w.torch - self.scene.env_origins
        self._update_contacts()
        # Orientation matters: wheels at the wall with the nose pointing DOWN is the wrong-way (upside-down) flip.
        # Wheel positions alone can't tell the two apart, so "on the wall" also requires the nose to point up.
        body_x_w = quat_apply(data.root_quat_w.torch, self._unit_x)  # robot's forward axis in the world
        self.nose_up.copy_(body_x_w[:, 2])
        # tipped back past vertical: the forward axis leans AWAY from the wall (-x); robots fall on their back this way
        self.past_vertical.copy_((-body_x_w[:, 0]).clamp(min=0.0))
        self.near_wall.copy_(root_pos[:, 0] > self.cfg.wall_x - 0.3)
        self.on_wall_upright.copy_(self.wheels_on_wall.all(dim=-1) & (self.nose_up > self.cfg.wall_upright_min))
        # IMU pitch from the gravity direction in the body frame (what the real IMU measures): g_b.x = -sin(pitch)
        self.pitch.copy_(torch.asin((-data.projected_gravity_b.torch[:, 0]).clamp(-1.0, 1.0)))
        # IR reading ~0 = front of the robot is at the wall -> start (and latch) the flip phase
        self._update_ir()
        self.flip_phase |= self.ir_dist.mean(dim=-1) < self.cfg.flip_ir_distance
        on_wall = self.on_wall_upright
        self.ever_on_wall |= on_wall
        touching = self.wheels_on_floor.any(dim=-1) | self.wheels_on_wall.any(dim=-1)
        self.airborne_time.copy_(
            torch.where(touching, torch.zeros_like(self.airborne_time), self.airborne_time + self.step_dt)
        )

        # issue the "hold" command once the robot is fully on the wall at the hold height
        self._command_prev.copy_(self.command)
        start_hold = (self.command == 0) & on_wall & (root_pos[:, 2] >= self.hold_height)
        self.z_hold.copy_(torch.where(start_hold, root_pos[:, 2], self.z_hold))
        self.command.copy_(torch.where(start_hold, torch.ones_like(self.command), self.command))

        self._dist.copy_(torch.linalg.norm(self.climb_target_w - data.root_pos_w.torch, dim=-1))
        torch.maximum(self.max_height, root_pos[:, 2], out=self.max_height)

        flying = self.airborne_time > self.cfg.airborne_time_limit
        fell = (self.max_height > 0.6) & (root_pos[:, 2] < 0.2)
        upside_down = (data.projected_gravity_b.torch[:, 2] > 0.7) & (root_pos[:, 2] < 0.3)
        # top (propeller side) facing the wall while close to it = the spinning props would strike the wall
        body_z_w = quat_apply(data.root_quat_w.torch, self._unit_z)
        prop_strike = (
            (body_z_w[:, 0] > 0.5) & (root_pos[:, 0] > self.cfg.wall_x - 0.3) & self.cfg.terminate_on_prop_strike
        )
        self._prop_strike = prop_strike
        # nose pointing down while at the wall = flipped onto the wall the wrong way (upside down / tail first)
        wrong_way = (
            (self.wheels_on_wall.any(dim=-1) | self.near_wall)
            & (self.nose_up < self.cfg.wrong_way_threshold)
            & self.cfg.terminate_on_wrong_way
        )
        self._wrong_way = wrong_way
        out_of_bounds = (
            (root_pos[:, 2] > 2.9)
            | (torch.abs(root_pos[:, 1]) > 1.0)
            | (root_pos[:, 0] < self.cfg.wall_x - 2.5)
            | (root_pos[:, 0] > self.cfg.wall_x + 0.1)
        )
        # once on the wall, it must stay on it: no wheel touching the wall for too long = fell / rolled back off
        detached = self.ever_on_wall & ~self.wheels_on_wall.any(dim=-1)
        self.off_wall_time.copy_(
            torch.where(detached, self.off_wall_time + self.step_dt, torch.zeros_like(self.off_wall_time))
        )
        fell_off_wall = (self.off_wall_time > self.cfg.wall_detach_time_limit) & self.cfg.terminate_on_wall_detach
        self._fell_off_wall = fell_off_wall
        # climbed too far: more than overshoot_margin above the commanded height (the hold height while climbing,
        # or the height where holding started), so climbing past the target is never worth it
        z_target = torch.where(self.command > 0, self.z_hold, self.hold_height)
        overshoot = (root_pos[:, 2] > z_target + self.cfg.overshoot_margin) & self.cfg.terminate_on_overshoot
        # every reason is kept separately so training logs and evaluation can say exactly why episodes end
        self._term = {
            "flying": flying,
            "fell": fell,
            "upside_down": upside_down,
            "prop_strike": prop_strike,
            "wrong_way": wrong_way,
            "fell_off_wall": fell_off_wall,
            "overshoot": overshoot,
            "out_of_bounds": out_of_bounds,
        }
        terminated = torch.stack(list(self._term.values())).any(dim=0)
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        return terminated, time_out

    def _success(self) -> torch.Tensor:
        """Holding: command is 'hold', on the wall nose-up, nearly still, close to where it started holding."""
        data = self.robot.data
        z = data.root_pos_w.torch[:, 2] - self.scene.env_origins[:, 2]
        speed = torch.linalg.norm(data.root_lin_vel_w.torch, dim=-1)
        return (
            (self.command > 0)
            & self.on_wall_upright
            & (speed < 0.1)
            & ((z - self.z_hold).abs() < 0.1)
        )

    def _get_rewards(self) -> torch.Tensor:
        dt = self.step_dt
        data = self.robot.data
        climbing = self._command_prev == 0
        holding = self.command > 0
        z = data.root_pos_w.torch[:, 2] - self.scene.env_origins[:, 2]
        speed_sq = torch.sum(torch.square(data.root_lin_vel_w.torch), dim=-1)
        on_wall = self.on_wall_upright.float()
        # ---- phase 1, approach: on the floor, IR not yet ~0. Drive square to the wall, chassis level.
        approach = (~self.flip_phase & ~self.on_wall_upright & climbing).float()
        ir_far = self.cfg.ir_range[1] - 1e-3
        sees_wall = (self.ir_dist < ir_far).all(dim=-1).float()  # both IR beams hit the wall (in range)
        ir_diff = (self.ir_dist[:, 0] - self.ir_dist[:, 1]).abs()  # equal readings = facing the wall square-on
        # ---- phase 2, flip: IR read ~0, now pitch 0 -> 90 deg. Rewarded per degree gained (and charged per degree
        # lost), so a full 0 -> 90 flip earns exactly rew_flip_pitch and rocking up and down earns nothing.
        pitch_now = self.pitch.clamp(0.0, math.pi / 2)
        pitch_prev = self.prev_pitch.clamp(0.0, math.pi / 2)
        terms = {
            "progress": self.cfg.rew_progress * (self.prev_dist - self._dist) * climbing.float(),
            "ir_align": self.cfg.rew_ir_align * torch.exp(-ir_diff / self.cfg.ir_align_scale) * sees_wall * approach
            * dt,
            "approach_level": self.cfg.rew_approach_level * torch.square(self.pitch) * approach * dt,
            "flip_pitch": self.cfg.rew_flip_pitch * (pitch_now - pitch_prev) / (math.pi / 2)
            * self.flip_phase.float(),
            # landing: paid as the rear wheels close the gap to the wall (one wheelbase -> 0), charged if it reopens,
            # so a full landing earns exactly rew_land
            "land": self.cfg.rew_land * (self.prev_rear_gap - self.rear_gap) / (2 * self.cfg.wheel_x_offset)
            * self.flip_phase.float(),
            # don't over-rotate: tipping back past vertical (away from the wall) is how flips end on the robot's back
            "over_rotate": self.cfg.rew_over_rotate * self.past_vertical * self.flip_phase.float() * dt,
            # ---- phase 3, on the wall (nose up)
            "wall_contact": self.cfg.rew_wall_contact * self.on_wall_upright.float() * dt,
            # anti-wobble, only while on the wall nose-up (the flip itself needs fast rotation, so it isn't penalised)
            "wall_ang_vel": self.cfg.rew_wall_ang_vel * torch.sum(torch.square(data.root_ang_vel_b.torch), dim=-1)
            * on_wall * dt,
            "wall_action_rate": self.cfg.rew_wall_action_rate
            * torch.sum(torch.square(self.actions - self.prev_actions), dim=-1) * on_wall * dt,
            "wall_straight": self.cfg.rew_wall_straight * torch.exp(-(1.0 - self.nose_up) / 0.02) * on_wall * dt,
            "hold_still": self.cfg.rew_hold_still * torch.exp(-speed_sq / 0.02) * holding.float() * dt,
            "hold_position": self.cfg.rew_hold_position * torch.exp(-(z - self.z_hold).abs() / 0.05) * holding.float()
            * dt,
            "thrust": self.cfg.rew_thrust * torch.mean(torch.square(self.thrust / self.cfg.thrust_max), dim=-1) * dt,
            "action_rate": self.cfg.rew_action_rate * torch.sum(torch.square(self.actions - self.prev_actions), dim=-1)
            * dt,
            "ang_vel": self.cfg.rew_ang_vel * torch.sum(torch.square(data.root_ang_vel_b.torch), dim=-1) * dt,
            "terminated": self.cfg.rew_terminated * self.reset_terminated.float(),
        }
        self.prev_dist.copy_(self._dist)
        self.prev_pitch.copy_(self.pitch)
        self.prev_rear_gap.copy_(self.rear_gap)
        reward = torch.zeros(self.num_envs, device=self.device)
        for key, value in terms.items():
            reward += value
            self._episode_sums[key] += value
        return reward

    # -------------------------------------------------------------------- reset

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        env_ids = cast(Sequence[int], env_ids)  # an index tensor/array at runtime; never None past this point

        # episode statistics (computed before the state is overwritten)
        success = self._success()[env_ids] & self.reset_time_outs[env_ids]
        self.last_episode_success[env_ids] = success
        self.last_episode_on_wall[env_ids] = self.ever_on_wall[env_ids]
        self.last_episode_hold_issued[env_ids] = self.command[env_ids] > 0
        log = self.extras.setdefault("log", {})
        for key, value in self._episode_sums.items():
            log[f"Episode_Reward/{key}"] = value[env_ids].mean() / self.max_episode_length_s
            value[env_ids] = 0.0
        floor_starts = self.start_mode[env_ids] == FLOOR
        log["Metrics/success_rate"] = success.float().mean()
        # how many floor starts got their IR to ~0 (reached the wall square-on) and started the flip
        log["Metrics/floor_start_began_flip"] = (
            (self.flip_phase[env_ids] & floor_starts).float().sum() / floor_starts.float().sum().clamp(min=1)
        )
        log["Metrics/floor_start_reached_wall"] = (
            (self.ever_on_wall[env_ids] & floor_starts).float().sum() / floor_starts.float().sum().clamp(min=1)
        )
        log["Metrics/max_height"] = self.max_height[env_ids].mean()
        log["Episode_Termination/terminated"] = self.reset_terminated[env_ids].float().mean()
        # share of the ending episodes that ended for each reason (an episode can trip more than one)
        for reason, flag in self._term.items():
            log[f"Episode_Termination/{reason}"] = (flag[env_ids] & self.reset_terminated[env_ids]).float().mean()

        super()._reset_idx(env_ids)
        n = len(env_ids)
        dev = self.device
        origins = self.scene.env_origins[env_ids]

        # --- start mode: floor facing the wall / on the wall climbing / on the wall already holding / mid-flip
        probs = torch.tensor(self.cfg.start_mode_probs, device=dev)
        mode = torch.multinomial(probs / probs.sum(), n, replacement=True)
        on_wall = (mode == WALL_CLIMB) | (mode == WALL_HOLD)
        self.start_mode[env_ids] = mode

        pos = torch.zeros(n, 3, device=dev)
        pos[:, 1] = sample_uniform(-0.3, 0.3, (n,), dev)
        contact_gap = self.cfg.ride_height + 0.002  # body origin to the surface, wheels just touching
        floor_dist = sample_uniform(*self.cfg.floor_start_distance, (n,), dev)
        wall_height = sample_uniform(*self.cfg.wall_start_height, (n,), dev)
        pos[:, 0] = torch.where(on_wall, self.cfg.wall_x - contact_gap, self.cfg.wall_x - floor_dist)
        pos[:, 2] = torch.where(on_wall, wall_height, torch.full_like(wall_height, contact_gap))

        zeros = torch.zeros(n, device=dev)
        floor_quat = quat_from_euler_xyz(zeros, zeros, sample_uniform(-0.3, 0.3, (n,), dev))
        wall_quat = torch.tensor(_ON_WALL_QUAT_XYZW, device=dev).expand(n, 4)
        quat = torch.where(on_wall.unsqueeze(-1), wall_quat, floor_quat)

        # mid-flip starts (curriculum): nose already pitched up by theta, front wheels against the wall, rear wheels
        # on the floor. Learning to FINISH the flip from here is much easier than discovering it from a floor start.
        mid_flip = mode == MID_FLIP
        lo, hi = self.cfg.mid_flip_pitch_deg
        theta = torch.deg2rad(sample_uniform(lo, hi, (n,), dev))
        # wheel centres sit at body (+/-half_base, -drop) in the side view; pitched nose-up by theta, the front one is
        # at x + half_base cos + drop sin and the rear one at z - half_base sin - drop cos
        half_base, drop = self.cfg.wheel_x_offset, self.cfg.wheel_drop
        wheel_gap = self.cfg.wheel_radius + 0.002
        flip_x = self.cfg.wall_x - wheel_gap - half_base * torch.cos(theta) - drop * torch.sin(theta)  # front on wall
        flip_z = wheel_gap + half_base * torch.sin(theta) + drop * torch.cos(theta)  # rear wheel touching the floor
        pos[:, 0] = torch.where(mid_flip, flip_x, pos[:, 0])
        pos[:, 2] = torch.where(mid_flip, flip_z, pos[:, 2])
        flip_quat = quat_from_euler_xyz(zeros, -theta, zeros)  # negative pitch about y = nose up
        quat = torch.where(mid_flip.unsqueeze(-1), flip_quat, quat)

        root_pose = torch.cat((pos + origins, quat), dim=-1)
        joint_pos = self.robot.data.default_joint_pos.torch[env_ids].clone()

        # wall starts begin "mid-climb": props pushing up and into the wall with thrust ~ supporting the weight
        # (push direction phi from the wall normal <=> tilt = -phi; force = (sin phi up, -cos phi into the wall))
        phi = math.radians(self.cfg.wall_start_push_angle)
        hover_thrust = min(self._weight / (2 * math.sin(phi)), self.cfg.thrust_max)
        hover_mag = hover_thrust / self.cfg.thrust_max
        tilt0 = torch.where(on_wall, torch.full_like(zeros, -phi), zeros).unsqueeze(-1).expand(-1, 2)
        joint_pos[:, self._tilt_ids] = tilt0
        thrust0 = torch.where(on_wall, torch.full_like(zeros, hover_thrust), zeros).unsqueeze(-1).expand(-1, 2)
        act0 = torch.tensor([math.sin(phi), -math.cos(phi)] * 2, device=dev) * hover_mag
        act0 = torch.where(on_wall.unsqueeze(-1), act0.expand(n, -1), torch.zeros(n, 4, device=dev))
        self.robot.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
        self.robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=dev), env_ids=env_ids)
        self.robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(joint_pos), env_ids=env_ids)

        # --- command: climb until the hold height, or already holding
        hold_height = sample_uniform(*self.cfg.hold_height, (n,), dev)
        climbing_on_wall = mode == WALL_CLIMB
        hold_height = torch.where(climbing_on_wall, torch.maximum(hold_height, wall_height + 0.2), hold_height)
        self.hold_height[env_ids] = hold_height
        self.command[env_ids] = (mode == WALL_HOLD).float()
        self.z_hold[env_ids] = wall_height

        target = torch.stack(
            (
                torch.full_like(zeros, self.cfg.wall_x - contact_gap),
                pos[:, 1],
                torch.full_like(zeros, self.cfg.wall_top),
            ),
            dim=-1,
        )
        self.climb_target_w[env_ids] = target + origins
        self.prev_dist[env_ids] = torch.linalg.norm(target - pos, dim=-1)
        # phases: floor starts begin in the approach phase at pitch 0; mid-flip and wall starts are already past the
        # IR ~0 point, so the flip phase is latched and the pitch they start with is not rewarded again
        start_pitch = torch.where(on_wall, torch.full_like(zeros, math.pi / 2), torch.where(mid_flip, theta, zeros))
        self.pitch[env_ids] = start_pitch
        self.prev_pitch[env_ids] = start_pitch
        self.flip_phase[env_ids] = mode != FLOOR
        self._gap_needs_init[env_ids] = True  # landing gap is read from the simulator on the first step
        self._dist[env_ids] = self.prev_dist[env_ids]
        self.max_height[env_ids] = pos[:, 2]
        self.airborne_time[env_ids] = 0.0
        self.ever_on_wall[env_ids] = on_wall
        self.off_wall_time[env_ids] = 0.0
        self.thrust[env_ids] = thrust0
        self.tilt_target[env_ids] = tilt0
        self.actions[env_ids] = act0
        self.prev_actions[env_ids] = act0
        self._prev_lin_vel_w[env_ids] = 0.0
        self._history_needs_fill[env_ids] = True
