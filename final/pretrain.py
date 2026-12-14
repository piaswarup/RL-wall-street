"""Stage 1: pretraining data + supervised MLP.

Teacher: a physics-based PD controller. A reduced two-contact model of the flip turns the desired pitch acceleration
into gimbal angles with SLSQP, subject to >= 2 N normal load on the wall and on the floor.
Student: GimbalPolicy, a small MLP that imitates the teacher's two gimbal angles.

    python pretrain.py --out runs/pretrain      ->  labels.npz, gimbal_policy.pt, metrics.json
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from torch import nn
from torch.nn import functional as F

# Measured chassis (CAD geometry and measured thrust), SI units.
MASS, LENGTH, DISTANCE, INERTIA = 2.63, 0.48, 0.183, 0.0657
COM_HEIGHT, PROP_HEIGHT, GRAVITY = 0.05077338403041825, 0.101, 9.81
THRUST = 25.2  # [N] per propeller, fixed
KP, KD, TARGET = 4.0, 4.0, math.pi / 2
MIN_WALL, MIN_FLOOR = 2.0, 2.0  # [N]


# ---------------------------------------------------------------------------------------------------------------------
# Teacher: analytical model + SLSQP allocator
# ---------------------------------------------------------------------------------------------------------------------

def predict(theta, omega, alpha):
    """[pitch torque, pitch accel, wall normal force, floor normal force] for gimbal angles alpha at fixed thrust."""
    half, h = LENGTH / 2, COM_HEIGHT
    s, c = np.sin(theta), np.cos(theta)
    jx, jz, dx, dz = half * s - h * c, half * c - h * s, half * c + h * s, -half * s - h * c
    inertia = INERTIA + MASS * (jx * jx + jz * jz)
    bias = MASS * ((jx * dx + jz * dz) * omega**2 + GRAVITY * jz)
    a, f = np.asarray(alpha), np.full(2, THRUST)
    q = f @ (half * np.sin(2 * theta + a) + np.array([-DISTANCE, DISTANCE]) * np.sin(a) - PROP_HEIGHT * np.cos(a))
    acc = (q - bias) / inertia
    ax, az = jx * acc + dx * omega**2, jz * acc + dz * omega**2
    return np.array([q, acc, f @ np.cos(theta + a) - MASS * ax, MASS * (GRAVITY + az) - f @ np.sin(theta + a)]), inertia, bias


def teacher(theta, omega, warm=None):
    """PD on pitch -> desired torque -> SLSQP gimbal angles [rear, front] (rad, relative to the chassis), or None."""
    _, inertia, bias = predict(theta, omega, np.zeros(2))
    target = inertia * (KP * (TARGET - theta) - KD * omega) + bias
    low, high = max(-math.pi, -math.pi / 2 - theta), min(math.pi, math.pi / 2 - theta)
    if low > high:
        return None
    seeds = [(0, 0), (low, high), (high, low), ((low + high) / 2,) * 2, (low, low), (high, high)]
    if warm is not None:
        seeds.insert(0, warm)
    for seed in seeds:
        r = minimize(lambda x: ((predict(theta, omega, x)[0][0] - target) / (THRUST * LENGTH)) ** 2,
                     np.clip(seed, low, high), method="SLSQP", bounds=[(low, high)] * 2,
                     constraints=[dict(type="ineq", fun=lambda x: predict(theta, omega, x)[0][2:] - [MIN_WALL, MIN_FLOOR])],
                     options=dict(ftol=1e-10, maxiter=80))
        margins = predict(theta, omega, r.x)[0][2:] - [MIN_WALL, MIN_FLOOR]
        if r.success and np.all(np.isfinite(r.x)) and margins.min() >= -1e-7:
            return r.x.copy()
    return None


def make_labels(count, seed):
    """Random flip states (pitch 5-89 deg, rate +-2.5 rad/s, perturbed previous command) labelled by the teacher."""
    rng = np.random.default_rng(seed)
    x, y = [], []
    for _ in range(count):
        theta, omega = rng.uniform(np.deg2rad(5), np.deg2rad(89)), rng.uniform(-2.5, 2.5)
        warm = float(rng.random() > 0.1)
        previous = np.zeros(2)
        if warm:
            anchor = teacher(theta, omega)
            if anchor is None:
                continue
            previous = anchor + rng.normal(0, 0.1, 2)
        label = teacher(theta, omega, previous if warm else None)
        if label is not None:
            x.append([theta, omega, *previous, warm])
            y.append(label)
    return np.array(x, dtype=np.float32), np.array(y, dtype=np.float32)


# ---------------------------------------------------------------------------------------------------------------------
# Student MLP
# ---------------------------------------------------------------------------------------------------------------------

class GimbalPolicy(nn.Module):
    """Input [pitch, pitch rate, previous rear, previous front, has-previous flag] -> [rear, front] gimbal angles."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(8, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(),
                                 nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 2))

    def forward(self, observation):
        theta, omega, rear, front, warm = observation.unbind(-1)
        features = torch.stack((theta, omega / 4, rear / 2, front / 2, warm, torch.sin(theta + rear),
                                torch.sin(theta + front), torch.cos(2 * theta)), dim=-1)
        alpha = torch.stack((rear, front), dim=-1) * warm.unsqueeze(-1) + self.net(features)
        absolute = torch.clamp(theta.unsqueeze(-1) + alpha, -math.pi / 2, math.pi / 2)
        return torch.clamp(absolute - theta.unsqueeze(-1), -math.pi, math.pi)


def gimbal_action(angles):
    """[rear, front] gimbal angles -> env action [front_fx, front_fz, rear_fx, rear_fz] (full thrust)."""
    return torch.stack((angles[:, 1].cos(), angles[:, 1].sin(), angles[:, 0].cos(), angles[:, 0].sin()), dim=-1)


def rollout(env, net, steps):
    """Fly the gimbal MLP in the Isaac Lab env from a mid-flip start. Yields (obs, action, pitch, pitch rate, done)."""
    u, n = env.unwrapped, env.unwrapped.num_envs
    obs, _ = env.reset()
    zero = torch.zeros(n, device=u.device)
    angles = net(torch.stack((u.pitch, zero, zero, zero, zero), dim=-1))
    tilt = torch.atan2(-angles.cos(), -angles.sin())[:, [1, 0]]  # pre-position the servos, motors at full thrust
    joints = u.robot.data.joint_pos.torch.clone()
    joints[:, u.props.tilt_ids] = tilt
    u.robot.write_joint_position_to_sim_index(position=joints, env_ids=torch.arange(n, device=u.device))
    u.tilt_target[:], u.thrust[:] = tilt, u.cfg.thrust_max
    done = torch.zeros(n, dtype=torch.bool, device=u.device)
    for step in range(steps):
        theta, omega = u.pitch.clone(), -u.robot.data.root_ang_vel_b.torch[:, 1]
        angles = net(torch.stack((theta, omega, angles[:, 0], angles[:, 1], zero + (step > 0)), dim=-1))
        action = gimbal_action(angles)
        yield obs, action, theta, omega, done
        reached = ((theta - math.pi / 2).abs() < math.pi / 180) & (omega.abs() < 0.1)
        obs, _, terminated, truncated, _ = env.step(action)
        done = done | reached | terminated | truncated
        if done.all():
            return


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train", type=int, default=3000)
    p.add_argument("--validation", type=int, default=300)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)

    tx, ty = make_labels(args.train, 2026)
    vx, vy = make_labels(args.validation, 9001)
    np.savez(args.out / "labels.npz", train_x=tx, train_y=ty, val_x=vx, val_y=vy)
    tx, ty, vx, vy = map(torch.from_numpy, (tx, ty, vx, vy))

    torch.manual_seed(2026)
    net = GimbalPolicy()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002)
    best = float("inf")
    for _ in range(100):
        for batch in torch.randperm(len(tx)).split(256):
            loss = F.smooth_l1_loss(net(tx[batch]), ty[batch], beta=0.025)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            error = (net(vx) - vy).abs().mean().item()
        if error < best:
            best = error
            torch.save(net.state_dict(), args.out / "gimbal_policy.pt")
    metrics = dict(train_labels=len(tx), validation_labels=len(vx), validation_mae_deg=math.degrees(best))
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
