"""Stage 3: PPO for driving to the wall, flipping, climbing and holding (env.py, all start modes).

Warm start: fly the gimbal MLP on mid-flip starts and clone it into the PPO actor. Then train PPO (RSL-RL).
"""
import argparse
from pathlib import Path

import torch

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--teacher", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--num-envs", type=int, default=2048)
parser.add_argument("--iterations", type=int, default=1000)
add_launcher_args(parser)
args = parser.parse_args()

from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab.utils import to_dict  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, check_rsl_rl_version, handle_deprecated_rsl_rl_cfg  # noqa: E402

from env import WallClimbEnv  # noqa: E402
from env_cfg import PPORunnerCfg, WallClimbEnvCfg  # noqa: E402
from pretrain import GimbalPolicy, rollout  # noqa: E402

cfg, ppo = WallClimbEnvCfg(), handle_deprecated_rsl_rl_cfg(PPORunnerCfg(), check_rsl_rl_version())
cfg.scene.num_envs = args.num_envs
cfg.seed = ppo.seed = 2026
all_modes, flip_range = cfg.start_mode_probs, cfg.mid_flip_pitch_deg
cfg.start_mode_probs, cfg.mid_flip_pitch_deg = (0.0, 0.0, 0.0, 1.0), (5.0, 15.0)  # warm start: mid-flip only
args.device = ppo.device = cfg.sim.device

with launch_simulation(cfg, args):
    env = WallClimbEnv(cfg)

    # 1. fly the gimbal MLP and record (actor observation, MLP action) pairs
    teacher = GimbalPolicy().eval().to(env.device)
    teacher.load_state_dict(torch.load(args.teacher, map_location=env.device, weights_only=True))
    with torch.no_grad():
        pairs = [(obs["policy"][~done], action[~done]) for obs, action, _, _, done in rollout(env, teacher, 200)]
    x, y = torch.cat([p[0] for p in pairs]), torch.cat([p[1] for p in pairs])

    # 2. clone it into the PPO actor
    env.cfg.start_mode_probs, env.cfg.mid_flip_pitch_deg = all_modes, flip_range
    wrapped = RslRlVecEnvWrapper(env, clip_actions=ppo.clip_actions)
    train_cfg = to_dict(ppo)
    for model in ("actor", "critic"):  # legacy keys the installed rsl-rl rejects
        for key in ("stochastic", "init_noise_std", "noise_std_type", "state_dependent_std"):
            train_cfg[model].pop(key, None)
    runner = OnPolicyRunner(wrapped, train_cfg, log_dir=str(args.output), device=ppo.device)
    actor = runner.alg.get_policy()
    actor.update_normalization({"policy": x})
    optimizer = torch.optim.Adam(actor.parameters(), lr=3e-4)
    for _ in range(400):
        batch = torch.randint(len(x), (512,), device=x.device)
        loss = (actor({"policy": x[batch]}) - y[batch]).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print("cloned", len(x), "samples, loss", loss.item(), flush=True)
    runner.save(str(args.output / "model_cloned.pt"))

    # 3. PPO on all start modes (checkpoints every 100 iterations in --output)
    wrapped.reset()
    runner.learn(num_learning_iterations=args.iterations)
    runner.save(str(args.output / "model_final.pt"))
    wrapped.close()
