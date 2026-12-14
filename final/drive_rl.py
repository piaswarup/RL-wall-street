"""Stage 3 warm start: clone the gimbal MLP into the PPO actor of the existing env, then save it as a checkpoint.

run.sbatch then trains PPO from it with the existing setup:  isaaclab train --task WallStreet-Wall-Climb-Direct
"""
import argparse
import sys
from pathlib import Path

import torch

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--teacher", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
add_launcher_args(parser)
args = parser.parse_args()
sys.argv = [sys.argv[0], "physics=newton_mjwarp"]

import gymnasium as gym  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab.utils import to_dict  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, check_rsl_rl_version, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

import wall_street_rl.tasks  # noqa: E402, F401
from pretrain import GimbalPolicy, rollout  # noqa: E402

TASK = "WallStreet-Wall-Climb-Direct"
cfg, ppo = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
ppo = handle_deprecated_rsl_rl_cfg(ppo, check_rsl_rl_version())
cfg.scene.num_envs = 128
cfg.start_mode_probs = (0.0, 0.0, 0.0, 1.0)  # mid-flip only
cfg.mid_flip_pitch_deg = (5.0, 15.0)
args.device = ppo.device = cfg.sim.device

with launch_simulation(cfg, args):
    env = gym.make(TASK, cfg=cfg)
    teacher = GimbalPolicy().eval().to(cfg.sim.device)
    teacher.load_state_dict(torch.load(args.teacher, map_location=cfg.sim.device, weights_only=True))
    with torch.no_grad():
        pairs = [(obs["policy"][~done], action[~done]) for obs, action, _, _, done in rollout(env, teacher, 200)]
    x, y = torch.cat([p[0] for p in pairs]), torch.cat([p[1] for p in pairs])

    train_cfg = to_dict(ppo)
    for model in ("actor", "critic"):  # legacy keys the installed rsl-rl rejects
        for key in ("stochastic", "init_noise_std", "noise_std_type", "state_dependent_std"):
            train_cfg[model].pop(key, None)
    runner = OnPolicyRunner(RslRlVecEnvWrapper(env, clip_actions=ppo.clip_actions), train_cfg, device=ppo.device)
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
    args.output.parent.mkdir(parents=True, exist_ok=True)
    runner.save(str(args.output))
    env.close()
