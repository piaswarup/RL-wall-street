"""Stage 2: fine-tune the pretrained MLP for wheel contact forces during the flip-up (existing env, mid-flip starts).

Score = 100 * success rate + 2 * fraction of steps with >= 5 N on the wall (front wheels) and floor (rear wheels).
Random search over 8 output-layer parameters; kept only if it beats the pretrained MLP on a held-out seed.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--pretrained", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
add_launcher_args(parser)
args = parser.parse_args()
sys.argv = [sys.argv[0], "physics=newton_mjwarp"]

import gymnasium as gym  # noqa: E402

from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

import wall_street_rl.tasks  # noqa: E402, F401
from pretrain import GimbalPolicy, rollout  # noqa: E402

TASK = "WallStreet-Wall-Climb-Direct"
cfg, _ = resolve_task_config(TASK, "")
cfg.scene.num_envs = 32
cfg.start_mode_probs = (0.0, 0.0, 0.0, 1.0)  # mid-flip only
cfg.mid_flip_pitch_deg = (5.0, 15.0)
args.device = cfg.sim.device

with launch_simulation(cfg, args):
    env = gym.make(TASK, cfg=cfg)
    forces = env.unwrapped.scene["wheel_forces"]
    front, _ = forces.find_sensors(["wheel_fl", "wheel_fr"], preserve_order=True)
    rear, _ = forces.find_sensors(["wheel_rl", "wheel_rr"], preserve_order=True)
    net = GimbalPolicy().eval().to(env.unwrapped.device)
    original = torch.load(args.pretrained, map_location=env.unwrapped.device, weights_only=True)
    top = original["net.6.weight"].abs().topk(3, dim=1).indices

    def weights(params):
        w = {k: v.clone() for k, v in original.items()}
        delta = torch.as_tensor(params.reshape(2, 4), dtype=torch.float32, device=top.device)
        w["net.6.bias"] += delta[:, 0]
        w["net.6.weight"].scatter_add_(1, top, delta[:, 1:])
        return w

    @torch.inference_mode()
    def trial(params, seed):
        net.load_state_dict(weights(params))
        env.unwrapped.seed(seed)
        good = steps = success = 0
        for _, _, theta, omega, done in rollout(env, net, 300):
            f = forces.data.net_normal_forces_w.torch
            loaded = (-f[:, front, 0].sum(-1) >= 5.0) & (f[:, rear, 2].sum(-1) >= 5.0)
            steps, good = steps + ~done, good + (~done & loaded)
            success = success | (~done & ((theta - torch.pi / 2).abs() < torch.pi / 180) & (omega.abs() < 0.1))
        rate, fraction = success.float().mean().item(), (good / steps.clamp(min=1)).mean().item()
        return dict(seed=seed, success_rate=rate, contact_fraction=fraction, score=100 * rate + 2 * fraction)

    rng = np.random.default_rng(2026)
    best_params, best = np.zeros(8), trial(np.zeros(8), 2026)
    for generation in range(4):
        for _ in range(6):
            params = best_params + rng.normal(0, 0.12 * 0.75**generation, 8)
            result = trial(params, 2026)
            if result["score"] > best["score"]:
                best_params, best = params, result
        print("generation", generation, "best", round(best["score"], 3), flush=True)

    tuned, pretrained = trial(best_params, 9001), trial(np.zeros(8), 9001)  # held-out seed
    if tuned["score"] < pretrained["score"] or tuned["success_rate"] < pretrained["success_rate"]:
        best_params, tuned = np.zeros(8), pretrained
    args.output.mkdir(parents=True, exist_ok=False)
    torch.save({k: v.cpu() for k, v in weights(best_params).items()}, args.output / "gimbal_policy.pt")
    (args.output / "results.json").write_text(json.dumps(dict(selected=tuned, pretrained=pretrained), indent=2))
    print("selected", json.dumps(tuned), flush=True)
    env.close()
