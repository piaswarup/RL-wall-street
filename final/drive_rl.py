"""drive_rl.py teaches the robot to drive to the wall, flip onto it, climb, and hold still.

The PPO learns to copy the flip network taught in pretrain.py. It then practices the whole
task with PPO. Our current iterations is set at 1000.
"""
import argparse 
from pathlib import Path 

import torch # Our nueral network library

# add_launcher_args adds the simulator's own options, launch_simulation starts the simulator.
from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--teacher", type=Path, required=True)  
parser.add_argument("--output", type=Path, required=True)  # folder for the saved models
parser.add_argument("--num-envs", type=int, default=2048)  # robots training at the same time
parser.add_argument("--iterations", type=int, default=1000)  # rounds of PPO training
add_launcher_args(parser)
args = parser.parse_args()

from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab.utils import to_dict  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, check_rsl_rl_version, handle_deprecated_rsl_rl_cfg  # noqa: E402

from env import WallClimbEnv  # noqa: E402
from env_cfg import PPORunnerCfg, WallClimbEnvCfg  # noqa: E402
from pretrain import GimbalPolicy, rollout  # noqa: E402

# load the simulation and PPO settings
cfg, ppo = WallClimbEnvCfg(), handle_deprecated_rsl_rl_cfg(PPORunnerCfg(), check_rsl_rl_version())
cfg.scene.num_envs = args.num_envs

cfg.seed = ppo.seed = 2026

# remember the starting positions then start every robot just beginning its flip tilted 5-15 degrees
all_modes, flip_range = cfg.start_mode_probs, cfg.mid_flip_pitch_deg
cfg.start_mode_probs, cfg.mid_flip_pitch_deg = (0.0, 0.0, 0.0, 1.0), (5.0, 15.0)
args.device = ppo.device = cfg.sim.device

with launch_simulation(cfg, args):
    env = WallClimbEnv(cfg)

    # let the flip network fly the robots and record what they sensed and what it did
    teacher = GimbalPolicy().eval().to(env.device)
    teacher.load_state_dict(torch.load(args.teacher, map_location=env.device, weights_only=True))
    with torch.no_grad():
        # skip robots that have already finished or crashed
        pairs = [(obs["policy"][~done], action[~done]) for obs, action, _, _, done in rollout(env, teacher, 200)]
    x, y = torch.cat([p[0] for p in pairs]), torch.cat([p[1] for p in pairs])  # x = sensor readings, y = actions

    # train the PPO network to copy those actions
    env.cfg.start_mode_probs, env.cfg.mid_flip_pitch_deg = all_modes, flip_range  # back to the normal starts
    wrapped = RslRlVecEnvWrapper(env, clip_actions=ppo.clip_actions)
    train_cfg = to_dict(ppo)


    # remove old settings that our version of rsl-rl doesn't accept
    for model in ("actor", "critic"):
        for key in ("stochastic", "init_noise_std", "noise_std_type", "state_dependent_std"):
            train_cfg[model].pop(key, None)
    args.output.mkdir(parents=True, exist_ok=True)  # make the output folder before saving into it
    runner = OnPolicyRunner(wrapped, train_cfg, log_dir=str(args.output), device=ppo.device)
    actor = runner.alg.get_policy()  # the network that controls the robot
    actor.update_normalization({"policy": x})  # learn the usual range of each sensor so they're on a similar scale
    optimizer = torch.optim.Adam(actor.parameters(), lr=3e-4)
    
    for _ in range(400):
        batch = torch.randint(len(x), (512,), device=x.device)
        loss = (actor({"policy": x[batch]}) - y[batch]).square().mean()  # checks how far off the copy is
        # adjust the network to be a little less wrong
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print("cloned", len(x), "samples, loss", loss.item(), flush=True)
    runner.save(str(args.output / "model_cloned.pt"))  # saved before PPO so we can compare the two later

    # practice with PPO from the floor, partway through a flip, and on the wall
    wrapped.reset()
    runner.learn(num_learning_iterations=args.iterations)  # also saves a checkpoint every 100 rounds
    runner.save(str(args.output / "model_final.pt"))
    wrapped.close()
