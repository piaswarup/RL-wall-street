"""Tests the environment, then measures how often each network does each task.

First we check the env itself (resets, sensor sizes, thrust, random actions). Then we run 100 robots per task for one
full 12 s episode each. A robot only counts until its episode ends, since the env resets it right after.

    python evaluate.py --run <OUT from run.sbatch>   ->  <run>/evaluation.json
"""
import argparse
import json
from pathlib import Path

import torch

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--run", type=Path, required=True)  # output folder of run.sbatch
parser.add_argument("--envs", type=int, default=100)  # robots per task
add_launcher_args(parser)
args = parser.parse_args()

from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab.utils import to_dict  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, check_rsl_rl_version, handle_deprecated_rsl_rl_cfg  # noqa: E402

from env import FLOOR, MID_FLIP, WALL_CLIMB, WALL_HOLD, WallClimbEnv  # noqa: E402
from env_cfg import PPORunnerCfg, WallClimbEnvCfg  # noqa: E402
from pretrain import GimbalPolicy, rollout  # noqa: E402

cfg, ppo = WallClimbEnvCfg(), handle_deprecated_rsl_rl_cfg(PPORunnerCfg(), check_rsl_rl_version())
cfg.scene.num_envs = args.envs
cfg.seed = 9001
cfg.mid_flip_pitch_deg = (5.0, 15.0)
args.device = ppo.device = cfg.sim.device


def start(env, mode):
    """makes every robot begin in one start mode."""
    env.cfg.start_mode_probs = tuple(float(i == mode) for i in range(4))


@torch.inference_mode()
def check_env(env):
    """basic checks on the env itself, no trained network involved."""
    n, checks = env.num_envs, {}
    for name, mode in (("floor", FLOOR), ("wall_climb", WALL_CLIMB), ("wall_hold", WALL_HOLD), ("mid_flip", MID_FLIP)):
        start(env, mode)
        obs, _ = env.reset()
        checks[f"{name}: every robot got this start"] = bool((env.start_mode == mode).all())
        checks[f"{name}: sensors finite, right size"] = all(
            tuple(obs[k].shape) == (n, size) and bool(obs[k].isfinite().all()) for k, size in (("policy", env.cfg.observation_space), ("critic", env.cfg.state_space)))
    start(env, FLOOR)
    env.reset()
    x0, ended = env.robot.data.root_pos_w.torch.clone(), torch.zeros(n, dtype=torch.bool, device=env.device)
    for _ in range(100):  # 2 s with the props off
        _, _, terminated, _, _ = env.step(torch.zeros(n, 4, device=env.device))
        ended |= terminated
    moved = (env.robot.data.root_pos_w.torch - x0).norm(dim=-1).max().item()
    checks[f"props off: robot stays put (moved {moved:.3f} m)"] = moved < 0.05 and not bool(ended.any())
    env.reset()
    down = torch.tensor([0.0, -1.0, 0.0, -1.0], device=env.device).expand(n, 4)  # full thrust into the floor
    for _ in range(50):
        env.step(down)
    thrust = env.thrust.mean().item()
    checks[f"full command: full thrust ({thrust:.1f} of {env.cfg.thrust_max:.1f} N)"] = abs(thrust / env.cfg.thrust_max - 1) < 0.02
    env.cfg.start_mode_probs = (0.25,) * 4
    env.reset()
    finite = True
    for _ in range(300):  # 6 s of random actions from all starts
        obs, reward, _, _, _ = env.step(2 * torch.rand(n, 4, device=env.device) - 1)
        finite &= bool(obs["policy"].isfinite().all() and obs["critic"].isfinite().all() and reward.isfinite().all())
    checks["random actions: nothing blows up"] = finite
    return checks


@torch.inference_mode()
def test_ppo(env, wrapped, policy, mode):
    """runs one full episode per robot and counts how far each one got."""
    start(env, mode)
    obs, _ = wrapped.reset()
    n, dt = env.num_envs, env.step_dt
    alive = torch.ones(n, dtype=torch.bool, device=env.device)
    at_wall, on_wall, hold, crashed, last_ok = (torch.zeros_like(alive) for _ in range(5))
    streak, longest, drop = (torch.zeros(n, device=env.device) for _ in range(3))
    why = {}
    for _ in range(int(env.max_episode_length) + 1):
        obs, _, dones, extras = wrapped.step(policy(obs))
        dones = dones.bool()
        ended = alive & dones & ~extras["time_outs"].bool()
        crashed |= ended
        for reason, flag in env._term.items():
            why[reason] = why.get(reason, 0) + int((flag & ended).sum())
        alive = alive & ~dones  # everything below only looks at robots still in their first episode
        at_wall |= alive & env.flip_phase  # front wheels touched the wall
        on_wall |= alive & env.on_wall_upright  # all 4 wheels on the wall, nose up
        hold |= alive & (env.command > 0)  # got to its target height
        ok = env._success()  # env's own definition: on wall, under 0.1 m/s, within 10 cm of where hold began
        last_ok = torch.where(alive, ok, last_ok)
        streak = torch.where(alive & ok, streak + dt, torch.zeros_like(streak))
        longest = torch.maximum(longest, streak)
        z = env.robot.data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]
        drop = torch.where(alive & (env.command > 0), torch.maximum(drop, env.z_hold - z), drop)
        if not alive.any():
            break
    assert not alive.any(), "some episodes never ended"
    return dict(robots=n, front_reached_wall=int(at_wall.sum()), all_wheels_on_wall=int(on_wall.sum()),
                reached_target_height=int(hold.sum()), holding_at_end=int((last_ok & ~crashed).sum()),
                held_2s_or_more=int((longest >= 2).sum()), crashed=int(crashed.sum()),
                median_slide_down_m=round(drop[hold].median().item(), 3) if hold.any() else None,
                crash_reasons={k: v for k, v in why.items() if v})


@torch.inference_mode()
def test_mlp(env, net):
    """flip success of the gimbal MLP, same definition as contact_rl.py (within 1 degree of vertical, almost still)."""
    start(env, MID_FLIP)
    good = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for _, _, theta, omega, done in rollout(env, net, 300):
        good |= ~done & ((theta - torch.pi / 2).abs() < torch.pi / 180) & (omega.abs() < 0.1)
    return dict(robots=env.num_envs, flipped_up=int(good.sum()))


with launch_simulation(cfg, args):
    env = WallClimbEnv(cfg)
    results = dict(env_checks=check_env(env))
    for name, passed in results["env_checks"].items():
        print("CHECK", "PASS" if passed else "FAIL", name, flush=True)

    mlp = GimbalPolicy().eval().to(env.device)
    mlp.load_state_dict(torch.load(args.run / "contact_rl" / "gimbal_policy.pt", map_location=env.device, weights_only=True))
    results["flip network"] = dict(flip=test_mlp(env, mlp))
    print("RESULT flip network", json.dumps(results["flip network"]), flush=True)

    wrapped = RslRlVecEnvWrapper(env, clip_actions=ppo.clip_actions)
    train_cfg = to_dict(ppo)
    for model in ("actor", "critic"):  # same cleanup as drive_rl.py
        for key in ("stochastic", "init_noise_std", "noise_std_type", "state_dependent_std"):
            train_cfg[model].pop(key, None)
    runner = OnPolicyRunner(wrapped, train_cfg, log_dir=None, device=ppo.device)
    for label, file in (("before PPO", "model_cloned.pt"), ("after PPO", "model_final.pt")):
        runner.load(str(args.run / "drive_rl" / file))
        policy = runner.get_inference_policy(device=env.device)
        results[label] = {}
        for name, mode in (("floor", FLOOR), ("flip", MID_FLIP), ("wall_climb", WALL_CLIMB), ("wall_hold", WALL_HOLD)):
            env.seed(9001)
            results[label][name] = test_ppo(env, wrapped, policy, mode)
            print("RESULT", label, name, json.dumps(results[label][name]), flush=True)
    (args.run / "evaluation.json").write_text(json.dumps(results, indent=2) + "\n")
    env.close()
