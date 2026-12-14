"""This is the 2nd file of the training pipeline. It fine tunes the pretrained gimbal network in such a way that the wheels stay in contact during the flip up.
It works by having episodes starting mid flip at a couple degrees off the floor and 32 instances run in parallel.
We have a set of weigths that are scored as 100*success_rate + 2*contact_fraction. In this case 'success' is defined as the robot ending up within 1 degree of vertical with a pitch chanign rate less than 0.1 rad/s. Contact_fraction is how long(no of steps) the front and rear wheels push greater than 5N into the wall and floor. We weight the success by 100 so success matters more than contact.
The optimizing algorithm we used is a simple random search. We add Gaussian noise to parameters, the run it and see if the score changes. We then keep or edit the changes and then shrink the noise.
We keep the tuned weights only if it performs better than the pretrained model on a new seed.
"""
import argparse
import json #used to write the results file and printing final scores
from pathlib import Path # we use Path for file and folder paths for input weights and the output folder.

import numpy as np#we need np for the search vector and random number generator for the random search
import torch#we use torch for the nerual network and loading and saving the weights

from isaaclab.app import add_launcher_args, launch_simulation # we used isaac Lab from NVIDIA. we use add_launcher_args to add the command line flags to our parser and launch_simulation to start and shut the simulator down

parser = argparse.ArgumentParser()
parser.add_argument("--pretrained", type=Path, required=True)#using weights from pretrain.py
parser.add_argument("--output", type=Path, required=True)#folder for new weights and results
add_launcher_args(parser)
args = parser.parse_args()

from env import WallClimbEnv  # noqa: E402
from env_cfg import WallClimbEnvCfg  # noqa: E402
from pretrain import GimbalPolicy, rollout  # noqa: E402

#configuration of env
cfg = WallClimbEnvCfg()
cfg.scene.num_envs = 32 #simulating 32 robots in parallel
cfg.start_mode_probs = (0.0, 0.0, 0.0, 1.0)  # only using mid flip starting mode
cfg.mid_flip_pitch_deg = (5.0, 15.0)# starting at 5-15 degrees
args.device = cfg.sim.device

with launch_simulation(cfg, args):
    env = WallClimbEnv(cfg)
    forces = env.scene["wheel_forces"]#we're using a wheel contact sensor to tell us the force on each wheel.
    front, _ = forces.find_sensors(["wheel_fl", "wheel_fr"], preserve_order=True)#finding sensor for front wheel
    rear, _ = forces.find_sensors(["wheel_rl", "wheel_rr"], preserve_order=True)#finding sensor of rrear wheel
    net = GimbalPolicy().eval().to(env.device)#loads the initial netwrok and move to sim device
    original = torch.load(args.pretrained, map_location=env.device, weights_only=True)
    top = original["net.6.weight"].abs().topk(3, dim=1).indices  #last layer of the netwrok and one row per output in the weight matrix

    def weights(params):
        """
        this returns a copy of the pretrained weights with the search parameters added.

        params holds a numpy array with bias change and change to each top 3 weight for the rear gimbal, front gimbel.
        """
        w = {k: v.clone() for k, v in original.items()}
        delta = torch.as_tensor(params.reshape(2, 4), dtype=torch.float32, device=top.device)
        w["net.6.bias"] += delta[:, 0]#we're chainging one bias per output
        w["net.6.weight"].scatter_add_(1, top, delta[:, 1:])
        return w

    @torch.inference_mode() # we did this to speed it up since we wouldn't need gradients.
    def trial(params, seed):
        """
        runs one batch of 32 robots starting mid flip with the given params and scores it.

        We're using a seed to fix random starting states.
        Returns: dictionary with seed, success rate, contact fraction, combined score.
        """
        net.load_state_dict(weights(params))
        env.seed(seed)
        good = steps = success = 0
        # rollout in the pretrain py file resets the env, positions servos, and steps the network to 300 steps. It returns the pitch theta, pitch rate, and which robots finished.
        for _, _, theta, omega, done in rollout(env, net, 300):
            f = forces.data.net_normal_forces_w.torch#contact force on each wheel
            loaded = (-f[:, front, 0].sum(-1) >= 5.0) & (f[:, rear, 2].sum(-1) >= 5.0)
            steps, good = steps + ~done, good + (~done & loaded)# countsactive steps and how many of them have contact
            success = success | (~done & ((theta - torch.pi / 2).abs() < torch.pi / 180) & (omega.abs() < 0.1)) #defined as within 1 degree from vertical, pitch rate below 0.1
        rate, fraction = success.float().mean().item(), (good / steps.clamp(min=1)).mean().item() # how many of the 32 orbots succeed and fraction is avg of steps with both contacts
        return dict(seed=seed, success_rate=rate, contact_fraction=fraction, score=100 * rate + 2 * fraction)

#randomized search
#we start from pretrained network and in each generation we try 6 random nudges. We do them aroudn the best parameters so far and keep any that score higher and keep iterating like that.
#we start with noise levels of 0.12 and shrink them by 0.75 each generation.
    rng = np.random.default_rng(2026) #using fixed seed so we can reproduce search
    best_params, best = np.zeros(8), trial(np.zeros(8), 2026)
    for generation in range(4):
        for _ in range(6):
            params = best_params + rng.normal(0, 0.12 * 0.75**generation, 8)
            result = trial(params, 2026)
            if result["score"] > best["score"]:
                best_params, best = params, result
        print("generation", generation, "best", round(best["score"], 3), flush=True)
# we realized that because every serach uses seed 2026, the tuned weights could just be good for this set of 32 starts. so we're retesting the tuned and original networks on a new seed. Then, we compare the performance and keep whatever scores higher.
    tuned, pretrained = trial(best_params, 9001), trial(np.zeros(8), 9001)  # held-out seed
    if tuned["score"] < pretrained["score"] or tuned["success_rate"] < pretrained["success_rate"]:
        best_params, tuned = np.zeros(8), pretrained
# saving the results
    args.output.mkdir(parents=True, exist_ok=False)
    torch.save({k: v.cpu() for k, v in weights(best_params).items()}, args.output / "gimbal_policy.pt")
    (args.output / "results.json").write_text(json.dumps(dict(selected=tuned, pretrained=pretrained), indent=2))
    print("selected", json.dumps(tuned), flush=True)
    env.close()
