"""This is the 1st file of the training pipeline. It makes the pretraining data and trains a small network to copy a physics based controller.
The teacher is a PD controller on pitch. It uses a simple model of the robot touching the wall and floor, and picks the two gimbal angles with an optimizer (SLSQP) so the wheels still push at least 2N into the wall and floor.
The student is GimbalPolicy, a small MLP that learns to output the same gimbal angles as the teacher, so we don't have to run the slow optimizer in the sim.
contact_rl.py and drive_rl.py both start from the network this file saves.

    python pretrain.py --out runs/pretrain      ->  labels.npz, gimbal_policy.pt, metrics.json
"""
import argparse
import json  # used to write the metrics file
import math
from pathlib import Path  # used for the output folder

import numpy as np  # the teacher model is all numpy
import torch  # the student network is torch
from scipy.optimize import minimize  # SLSQP optimizer the teacher uses to pick gimbal angles
from torch import nn
from torch.nn import functional as F

# Measured chassis (CAD geometry and measured thrust), SI units.
MASS, LENGTH, DISTANCE, INERTIA = 2.63, 0.48, 0.183, 0.0657
COM_HEIGHT, PROP_HEIGHT, GRAVITY = 0.05077338403041825, 0.101, 9.81
THRUST = 25.2  # We keep this amount of thrust fixed per propeller in Newtons to simplify the model
KP, KD, TARGET = 4.0, 4.0, math.pi / 2 #Pre-determined constants for KP and KD along with the angle we want it to flip onto
MIN_WALL, MIN_FLOOR = 2.0, 2.0  # [N] #Minimum normal forces we need the floor and wall to maintain


# ---------------------------------------------------------------------------------------------------------------------
# Teacher: simple physics model of the flip + optimizer that picks the gimbal angles
# ---------------------------------------------------------------------------------------------------------------------

def predict(theta, omega, alpha):
    """
    predicts what happens to the robot for a given set of gimbal angles.

    theta is pitch, omega is pitch rate, alpha is the [rear, front] gimbal angles.
    Returns: [pitch torque, pitch accel, wall push, floor push], plus the inertia and gravity/spin term the teacher needs.
    """
    half, h = LENGTH / 2, COM_HEIGHT
    s, c = np.sin(theta), np.cos(theta) # precompute sin and cos of theta to not keep retyping
    jx = half * s - h * c
    jz = half * c - h * s
    dx = half * c + h * s
    dz = -half * s - h * c
    inertia = INERTIA + MASS * (jx * jx + jz * jz)  # inertia about the floor contact point
    bias = MASS * ((jx * dx + jz * dz) * omega**2 + GRAVITY * jz)
    a, f = np.asarray(alpha), np.full(2, THRUST)
    q = f @ (half * np.sin(2 * theta + a) + np.array([-DISTANCE, DISTANCE]) * np.sin(a) - PROP_HEIGHT * np.cos(a))
    acc = (q - bias) / inertia  # torque from the props turned into pitch acceleration
    ax, az = jx * acc + dx * omega**2, jz * acc + dz * omega**2
    return np.array([q, acc, f @ np.cos(theta + a) - MASS * ax, MASS * (GRAVITY + az) - f @ np.sin(theta + a)]), inertia, bias


def teacher(theta, omega, warm=None):
    """
    the physics based controller the network learns to copy.

    PD on pitch gives the torque we want, then SLSQP finds gimbal angles that make that torque while keeping both wheels pushing.
    warm is an optional starting guess (like last step's angles).
    Returns: [rear, front] gimbal angles in radians relative to the chassis, or None if it can't find any.
    """
    _, inertia, bias = predict(theta, omega, np.zeros(2))
    target = inertia * (KP * (TARGET - theta) - KD * omega) + bias  # torque we want from the PD controller
    low, high = max(-math.pi, -math.pi / 2 - theta), min(math.pi, math.pi / 2 - theta)  # limits so the props never point into the floor or wall
    if low > high:
        return None
    # SLSQP can get stuck, so we try a few starting guesses and keep the first one that works
    seeds = [(0, 0), (low, high), (high, low), ((low + high) / 2,) * 2, (low, low), (high, high)]
    if warm is not None:
        seeds.insert(0, warm)
    for seed in seeds:
        r = minimize(lambda x: ((predict(theta, omega, x)[0][0] - target) / (THRUST * LENGTH)) ** 2,
                     np.clip(seed, low, high), method="SLSQP", bounds=[(low, high)] * 2,
                     constraints=[dict(type="ineq", fun=lambda x: predict(theta, omega, x)[0][2:] - [MIN_WALL, MIN_FLOOR])],
                     options=dict(ftol=1e-10, maxiter=80))
        margins = predict(theta, omega, r.x)[0][2:] - [MIN_WALL, MIN_FLOOR]  # double check both wheels still push at least 2N
        if r.success and np.all(np.isfinite(r.x)) and margins.min() >= -1e-7:
            return r.x.copy()
    return None


def make_labels(count, seed):
    """
    makes the pretraining data by asking the teacher what to do in a bunch of random flip states.

    count is how many states to try, seed fixes the random numbers so it's reproducible.
    Returns: inputs x [pitch, pitch rate, previous rear, previous front, has-previous flag] and labels y [rear, front].
    """
    rng = np.random.default_rng(seed)
    x, y = [], []
    for _ in range(count):
        theta, omega = rng.uniform(np.deg2rad(5), np.deg2rad(89)), rng.uniform(-2.5, 2.5)  # random pitch 5-89 deg and pitch rate
        warm = float(rng.random() > 0.1)  # 90% of the time we give it a previous command, 10% it starts from scratch
        previous = np.zeros(2)
        if warm:
            anchor = teacher(theta, omega)
            if anchor is None:
                continue
            previous = anchor + rng.normal(0, 0.1, 2)  # noisy version of the right answer so the net learns to fix small errors
        label = teacher(theta, omega, previous if warm else None)
        if label is not None:  # skip states where the teacher failed
            x.append([theta, omega, *previous, warm])
            y.append(label)
    return np.array(x, dtype=np.float32), np.array(y, dtype=np.float32)


# ---------------------------------------------------------------------------------------------------------------------
# Student: the MLP that copies the teacher
# ---------------------------------------------------------------------------------------------------------------------

class GimbalPolicy(nn.Module):
    """
    small network that copies the teacher.

    Input: [pitch, pitch rate, previous rear, previous front, has-previous flag].
    Output: [rear, front] gimbal angles.
    """

    def __init__(self):
        """4 layer MLP, 8 features in and 2 angles out."""
        super().__init__()
        self.net = nn.Sequential(nn.Linear(8, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(),
                                 nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 2))

    def forward(self, observation):
        """turns the 5 inputs into 8 features, then predicts a change from the previous angles and clamps it."""
        theta, omega, rear, front, warm = observation.unbind(-1)
        # scaled inputs plus some sin/cos terms so the net doesn't have to learn the trig itself
        features = torch.stack((theta, omega / 4, rear / 2, front / 2, warm, torch.sin(theta + rear),
                                torch.sin(theta + front), torch.cos(2 * theta)), dim=-1)
        alpha = torch.stack((rear, front), dim=-1) * warm.unsqueeze(-1) + self.net(features)  # previous angles + the net's correction
        # same limits as the teacher: props can't point into the floor or wall
        absolute = torch.clamp(theta.unsqueeze(-1) + alpha, -math.pi / 2, math.pi / 2)
        return torch.clamp(absolute - theta.unsqueeze(-1), -math.pi, math.pi)


def gimbal_action(angles):
    """
    turns [rear, front] gimbal angles into the env's action [front_fx, front_fz, rear_fx, rear_fz].

    It's just cos and sin of each angle, so both props are always at full thrust.
    """
    return torch.stack((angles[:, 1].cos(), angles[:, 1].sin(), angles[:, 0].cos(), angles[:, 0].sin()), dim=-1)


def rollout(env, net, steps):
    """
    runs the gimbal network in the Isaac Lab env from a mid flip start, one step at a time.

    contact_rl.py uses it to score weights and drive_rl.py uses it to collect data for copying into PPO.
    steps is the max number of steps.
    Yields: (obs, action, pitch, pitch rate, done) every step. It stops once every robot is done.
    """
    u, n = env.unwrapped, env.unwrapped.num_envs
    obs, _ = env.reset()
    zero = torch.zeros(n, device=u.device)
    angles = net(torch.stack((u.pitch, zero, zero, zero, zero), dim=-1))  # first guess with no previous command
    tilt = torch.atan2(-angles.cos(), -angles.sin())[:, [1, 0]]  # pre-position the servos, motors at full thrust
    joints = u.robot.data.joint_pos.torch.clone()
    joints[:, u.props.tilt_ids] = tilt
    u.robot.write_joint_position_to_sim_index(position=joints, env_ids=torch.arange(n, device=u.device))
    u.tilt_target[:], u.thrust[:] = tilt, u.cfg.thrust_max
    done = torch.zeros(n, dtype=torch.bool, device=u.device)
    for step in range(steps):
        theta, omega = u.pitch.clone(), -u.robot.data.root_ang_vel_b.torch[:, 1]  # read pitch and pitch rate from the sim
        angles = net(torch.stack((theta, omega, angles[:, 0], angles[:, 1], zero + (step > 0)), dim=-1))
        action = gimbal_action(angles)
        yield obs, action, theta, omega, done
        reached = ((theta - math.pi / 2).abs() < math.pi / 180) & (omega.abs() < 0.1)  # within 1 degree of vertical and almost stopped
        obs, _, terminated, truncated, _ = env.step(action)
        done = done | reached | terminated | truncated  # once a robot is done it stays done
        if done.all():
            return


def main():
    """makes the data, trains the network, and saves the best one."""
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)  # output folder
    p.add_argument("--train", type=int, default=3000)  # number of training states
    p.add_argument("--validation", type=int, default=300)  # number of validation states
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)

    # different seeds so validation states are new to the network
    tx, ty = make_labels(args.train, 2026)
    vx, vy = make_labels(args.validation, 9001)
    np.savez(args.out / "labels.npz", train_x=tx, train_y=ty, val_x=vx, val_y=vy)
    tx, ty, vx, vy = map(torch.from_numpy, (tx, ty, vx, vy))

    torch.manual_seed(2026)
    net = GimbalPolicy()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002)
    best = float("inf")
    for _ in range(100):  # 100 epochs, batches of 256
        for batch in torch.randperm(len(tx)).split(256):
            loss = F.smooth_l1_loss(net(tx[batch]), ty[batch], beta=0.025)  # how far the net's angles are from the teacher's
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            error = (net(vx) - vy).abs().mean().item()
        if error < best:  # only save when validation error gets better
            best = error
            torch.save(net.state_dict(), args.out / "gimbal_policy.pt")
    metrics = dict(train_labels=len(tx), validation_labels=len(vx), validation_mae_deg=math.degrees(best))
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
