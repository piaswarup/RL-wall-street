"""This is the 4th file of the pipeline. It loads the trained networks and records demo videos of the robot.

We run a handful of robots from each start and keep the best one for the video. We also save how many of them made it.
The video is a side view drawn from the sim: blue body, black wheels, and arrows for the force each propeller pushes
with (orange = front, green = rear).

    python record.py --run <OUT from run.sbatch>   ->  <run>/demos/*.mp4, summary.json
"""
import argparse
import json  # used to write the summary file
import shutil  # used to check if ffmpeg is around for mp4s
from pathlib import Path

import numpy as np
import torch

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--run", type=Path, required=True)  # output folder of run.sbatch
parser.add_argument("--envs", type=int, default=16)  # robots per demo, we keep the best one for the video
add_launcher_args(parser)
args = parser.parse_args()

import matplotlib  # noqa: E402

matplotlib.use("Agg")  # no screen on the cluster
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab.utils import to_dict  # noqa: E402
from isaaclab.utils.math import quat_apply  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, check_rsl_rl_version, handle_deprecated_rsl_rl_cfg  # noqa: E402

from env import FLOOR, MID_FLIP, WALL_CLIMB, WallClimbEnv  # noqa: E402
from env_cfg import PPORunnerCfg, WallClimbEnvCfg  # noqa: E402
from pretrain import GimbalPolicy, rollout  # noqa: E402

# name, start mode, which network, title on the video
DEMOS = [
    ("flipup", MID_FLIP, "ppo", "flip up from the floor onto the wall (final PPO policy)"),
    ("wall_climb", WALL_CLIMB, "ppo", "climbing up the wall, then holding (final PPO policy)"),
    ("floor_drive", FLOOR, "ppo", "driving on the floor to the wall, flip, climb (final PPO policy)"),
    ("flipup_contact_mlp", MID_FLIP, "mlp", "flip up with the contact-tuned gimbal MLP (stage 2)"),
]

cfg, ppo = WallClimbEnvCfg(), handle_deprecated_rsl_rl_cfg(PPORunnerCfg(), check_rsl_rl_version())
cfg.scene.num_envs = args.envs
cfg.seed = 0
cfg.mid_flip_pitch_deg = (5.0, 15.0)  # flip demos start nearly flat on the floor, same as contact_rl.py
args.device = ppo.device = cfg.sim.device


def snapshot(u):
    """grabs the side view (x, z) of the wheels and props, plus each prop's force arrow, for every robot."""
    d, origin = u.robot.data, u.scene.env_origins.unsqueeze(1)
    wheels = (d.body_pos_w.torch[:, u._wheel_body_ids] - origin)[..., [0, 2]]
    props = (d.body_pos_w.torch[:, u.props.prop_ids] - origin)[..., [0, 2]]
    ez = torch.tensor([0.0, 0.0, 1.0], device=u.device).expand(*props.shape[:2], 3)
    push = -quat_apply(d.body_quat_w.torch[:, u.props.prop_ids], ez)[..., [0, 2]]  # force points along -prop z
    push = push * (u.thrust / u.cfg.thrust_max).unsqueeze(-1)  # arrow length = how hard it's pushing
    return dict(wheels=wheels, props=props, push=push, z=d.root_pos_w.torch[:, 2], on_wall=u.on_wall_upright.clone(),
                hold=u.command > 0)


@torch.inference_mode()
def run_ppo(env, wrapped, policy, mode):
    """runs the PPO policy from one start for a full episode. Returns the frames and which robots crashed."""
    env.cfg.start_mode_probs = tuple(float(i == mode) for i in range(4))
    obs, _ = wrapped.reset()
    frames, alive = [], torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    crashed = torch.zeros_like(alive)
    for _ in range(int(env.max_episode_length) - 1):
        frames.append(snapshot(env) | dict(alive=alive.clone()))
        obs, _, dones, extras = wrapped.step(policy(obs))
        dones = dones.bool()
        crashed |= alive & dones & ~extras["time_outs"].bool()  # ended early = fell, flew off, etc
        alive &= ~dones  # env auto resets, so we stop drawing a robot once it's done
    return frames, crashed


@torch.inference_mode()
def run_mlp(env, net, mode):
    """runs the gimbal MLP from a mid flip start, same rollout contact_rl.py scores. Returns frames and crashes."""
    env.cfg.start_mode_probs = tuple(float(i == mode) for i in range(4))
    frames = []
    for _, _, _, _, done in rollout(env, net, 300):
        frames.append(snapshot(env) | dict(alive=~done))
    return frames, torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def pick(frames, crashed):
    """keeps the frames of the best robot: didn't crash, made it onto the wall, and got highest. Also counts results."""
    # skip frame 0, its wall flag is left over from the previous demo until the first step
    on_wall = torch.stack([f["on_wall"] & f["alive"] for f in frames[1:]]).any(0)
    held = torch.stack([f["hold"] & f["alive"] for f in frames]).any(0)
    height = torch.stack([torch.where(f["alive"], f["z"], 0) for f in frames]).amax(0)
    best = int(torch.argmax((~crashed) * 100 + on_wall * 10 + held * 10 + height))
    n = len(crashed)
    stats = dict(robots=n, no_crash=int((~crashed).sum()), reached_wall=int(on_wall.sum()), reached_hold=int(held.sum()),
                 shown_robot=best, shown_max_height_m=round(height[best].item(), 3))
    keep = [{k: v[best].cpu().numpy() for k, v in f.items()} for f in frames if f["alive"][best]]
    return keep, stats


def animate(frames, title, path, dt, wall_x, wheel_r):
    """draws the side view video. Uses mp4 if ffmpeg is there, otherwise a gif."""
    fig, ax = plt.subplots(figsize=(5, 7))
    ax.set_xlim(wall_x - 1.6, wall_x + 0.3)
    ax.set_ylim(-0.1, 2.6)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_ylabel("height [m]")
    ax.add_patch(Rectangle((wall_x, -0.1), 0.3, 2.7, color="#cfcfc8"))  # wall
    ax.add_patch(Rectangle((wall_x - 1.6, -0.1), 1.9, 0.1, color="#9aa0a6"))  # floor
    ax.set_title(title, fontsize=9)
    (body,) = ax.plot([], [], color="#2f5fd0", lw=6, solid_capstyle="round")
    (trail,) = ax.plot([], [], color="#2f5fd0", alpha=0.25, lw=1)
    wheels = [ax.add_patch(Circle((0, 0), wheel_r, color="black", zorder=4)) for _ in range(2)]
    arrows = [ax.annotate("", (0, 0), (0, 0), arrowprops=dict(arrowstyle="->", lw=2.5, color=c)) for c in ("#e8743b", "#2fae5a")]
    clock = ax.text(0.03, 0.97, "", transform=ax.transAxes, va="top", family="monospace")
    path_x, path_z = [], []

    def draw(i):
        """moves everything to frame i."""
        f = frames[i]
        front, rear = f["wheels"][:2].mean(0), f["wheels"][2:].mean(0)  # left and right wheels overlap in side view
        body.set_data([front[0], rear[0]], [front[1], rear[1]])
        wheels[0].center, wheels[1].center = tuple(front), tuple(rear)
        mid = (front + rear) / 2
        path_x.append(mid[0])
        path_z.append(mid[1])
        trail.set_data(path_x, path_z)
        for arrow, p, push in zip(arrows, f["props"], f["push"]):
            arrow.set_position(p)  # tail at the prop
            arrow.xy = p + 0.35 * push  # head, 35 cm at full thrust
        clock.set_text(f"t = {i * dt:4.1f} s" + ("   HOLD" if f["hold"] else ""))

    stride = max(1, round(1 / (25 * dt)))  # play back in real time at 25 fps
    anim = FuncAnimation(fig, draw, frames=range(0, len(frames), stride))
    if shutil.which("ffmpeg"):
        anim.save(path.with_suffix(".mp4"), writer=FFMpegWriter(fps=25, bitrate=2000))
    else:
        anim.save(path.with_suffix(".gif"), writer=PillowWriter(fps=25))
    plt.close(fig)


with launch_simulation(cfg, args):
    env = WallClimbEnv(cfg)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=ppo.clip_actions)
    train_cfg = to_dict(ppo)
    for model in ("actor", "critic"):  # same cleanup as drive_rl.py
        for key in ("stochastic", "init_noise_std", "noise_std_type", "state_dependent_std"):
            train_cfg[model].pop(key, None)
    runner = OnPolicyRunner(wrapped, train_cfg, log_dir=None, device=ppo.device)
    runner.load(str(args.run / "drive_rl" / "model_final.pt"))
    policy = runner.get_inference_policy(device=env.device)
    mlp = GimbalPolicy().eval().to(env.device)
    mlp.load_state_dict(torch.load(args.run / "contact_rl" / "gimbal_policy.pt", map_location=env.device, weights_only=True))

    out = args.run / "demos"
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, mode, which, title in DEMOS:
        frames, crashed = run_ppo(env, wrapped, policy, mode) if which == "ppo" else run_mlp(env, mlp, mode)
        frames, summary[name] = pick(frames, crashed)
        animate(frames, title, out / name, env.step_dt, cfg.wall_x, cfg.wheel_radius)
        print(name, json.dumps(summary[name]), flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    env.close()
