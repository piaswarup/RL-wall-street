# RL for Wall Climbing Robot

[![RL flip-up in Isaac Sim](submission/videos/contact-rl-flip.gif)](submission/README.md)

**[Read the final report on our project website](https://piaswarup.github.io/RL-wall-street/final.html)** · [Submission videos](submission/README.md)


Training a neural-network controller in simulation (NVIDIA Isaac Sim + Isaac Lab, PPO via RSL-RL) for a thrust-vectoring robot that can drive on the floor and flip itself onto a wall. Inspired by Disney Research / ETH Zurich's Vertigo robot.

**Project website:** https://piaswarup.github.io/RL-wall-street/

CompRobo Fall 2026

Team: Trevor McDonald, Pia Swarup, Aditi Lagisetty, Premkumar Sethumadhavan

## Supervised gimbal pretraining

The [controller imitation experiment](pretraining/README.md) trains the rear and front gimbal commands for the 4 kg chassis-matched controller. It runs independently of the Isaac Lab task.

## Contact-force reinforcement learning

The [contact RL experiment](contact_rl/README.md) targets 5 N on the floor and 10 N on the wall during the chassis-matched flip-up. It includes separate supervised and actuator-limited RL checkpoints.

## Goal-conditioned navigation and wall holds

The [navigation experiments](goal_rl/README.md) include signed floor travel, absolute wall height commands and examples of holding the robot at its starting height on the wall.
