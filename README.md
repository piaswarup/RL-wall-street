# RL for Wall Climbing Robot

[![RL flip-up in Isaac Sim](submission/videos/contact-rl-flip.gif)](submission/README.md)

**[Read the final report on our project website](https://piaswarup.github.io/RL-wall-street/final.html)** · [Submission videos](submission/README.md)


Training a neural-network controller in simulation (NVIDIA Isaac Sim + Isaac Lab, PPO via RSL-RL) for a thrust-vectoring robot that can drive on the floor and flip itself onto a wall. Inspired by Disney Research / ETH Zurich's Vertigo robot.

**Project website:** https://piaswarup.github.io/RL-wall-street/

CompRobo Fall 2026

Team: Trevor McDonald, Pia Swarup, Aditi Lagisetty, Premkumar Sethumadhavan

## Final code

Everything needed to run is within the [`final/`](final/) folder of the repo. The rest of the repo holds all of our earlier experiments as we were trying to get a working model.

Our final code is in the `final` folder, and it is split up by each stage of training. The first stage is `pretrain.py`. It has our physics based controller, the code that creates essentially an answer key, and the neural network that learns from it. The second stage is `contact_rl.py`, which loads that pretrained network and improves it using contact forces. The last stage is `drive_rl.py`, which copies our flip network into a larger network and then uses PPO to train it on the whole sequence of driving to the wall, flipping, climbing, and holding. Each stage saves its own version of the model, so we can always go back and compare a new model to the one before it.

The rest of the `final` folder is what these stages need to run. The `env.py` file is the world our robot trains in. It controls what the robot can sense, how its propellers push, how it gets rewarded, and when an attempt ends. The `env_cfg.py` file has all of the settings for that world, such as the friction, the starting positions, how much each reward is worth, and the PPO settings. Keeping these in one place means that we can change a setting once, and both reinforcement learning stages will use it. The `robot.usda` file is the model of our robot, based on our real measurements and CAD. We also have `physics_tests.py`, which checks that our trained network loads and gives valid outputs, and `run.sbatch`, which runs all three stages in order on the Unity cluster.

## How to run

**Requirements to run:** Linux and an NVIDIA GPU. We ran everything through the Unity Cluster.

Our repo is an external Isaac Lab project, which means Isaac Lab has to be cloned into a folder called 'IsaacLab' in the same parent folder as this repo. To clone both repos, here are the bash commands:

```bash
mkdir wall-street && cd wall-street
git clone https://github.com/piaswarup/RL-wall-street.git
git clone https://github.com/isaac-sim/IsaacLab.git
git -C IsaacLab checkout 39394453c
```

We used a virtual environment and used uv to do this. To install uv run the following:

```bash
curl -LsSf https://astral.sh/uv/0.13.9/install.sh | sh
```

Our build setup requires a uv version below 0.14.

The next step is to install Isaac Lab, PyTorch, and RSL-RL. It takes ~20 minutes the first time.

```bash
cd RL-wall-street
uv sync --frozen
```

Our project has three stages: pretraining, contact, and drive. The stages must run in order as they improve off of each other.

The first stage uses the teacher's controller to create example gimbal angles. It then trains a network that copies the movements of the gimbal. This is the part of the network that can do the flip up onto the wall.

The second stage adjusts that network to then be able to keep the wheels contacted to both the wall and floor with a normal force of at least 5 N for more of the flip. This improves on the previous policy (`gimbal_policy.pt`) created in the first stage.

The last stage puts the network into a PPO agent and trains it on the whole task of driving up to, flipping, climbing, and holding still on a wall.

Our `run.sbatch` file runs all three stages back to back on the unity cluster. To run, make sure you are located in the `final` folder:

```bash
mkdir -p logs
OUT=<your results folder> VENV=<your Isaac Lab environment> sbatch run.sbatch
```

To run each stage manually, look at the commands in `run.sbatch`.

## Earlier experiments

### Supervised gimbal pretraining

The [supervised learning experiment](pretraining/README.md) trains the rear and front gimbal commands for the 4 kg chassis-matched controller. It runs independently of the Isaac Lab task.

### Contact-force reinforcement learning

The [contact RL experiment](contact_rl/README.md) targets 5 N on the floor and 10 N on the wall during the chassis-matched flip-up. It includes separate supervised and actuator-limited RL checkpoints.

### Goal-conditioned navigation and wall holds

The [navigation experiments](goal_rl/README.md) include signed floor travel, absolute wall height commands and examples of holding the robot at its starting height on the wall.
