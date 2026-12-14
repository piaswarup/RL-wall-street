# Contact-force reinforcement learning

This experiment fine-tunes the pretrained two-gimbal policy for the 4 kg chassis in the Unity PhysX flip-up environment. The source checkpoint stays in `pretraining/gimbal_policy.pt`. Each job creates a separate output directory and a new loadable `policy/` bundle.

The policy still acts at 100 Hz with fixed 24.525 N commanded thrust per propeller. Its inputs are pitch, pitch rate and previous commands. Force measurements supply the training reward. Evaluation uses the same physical robot and actuator dynamics as the supervised baseline.

## Checkpoints and results

- [Actuator-limited RL weights](actuator_limited/gimbal_policy.pt)
- [Original supervised weights](../pretraining/gimbal_policy.pt)
- [Paired evaluations and limitations](RESULTS.md)

The cross-profile qualification selected the original supervised parameters. The separately saved RL checkpoint is specialized for the limited actuators. To run it in this simulator, pass `--policy-dir ~/RL-wall-street/contact_rl/actuator_limited`. Its architecture is shared with the supervised policy.

## Reward and search

Each 1 ms physics sample supplies the summed rear-wheel floor normal load and front-wheel wall normal load. Let `b` be 1 when both reach 5 N and 10 N respectively, and 0 otherwise. Let `q` be the smaller of the two fractions of target load, clipped to [0, 1]. Mean values are calculated over the entire transition, including motor startup.

The episode return is `4 * reached + pitch_progress + 2 * mean(b) + mean(q) - 3 * body_collision - outside_plane`. Reaching the goal requires pitch within 1° of vertical and speed below 0.1 rad/s. Pitch progress is scaled from the initial 5° to vertical and clipped to [0, 1]. Excursions beyond 5° out of plane incur a penalty. Contact measurements are unilateral. A brief gap or force shortfall still counts against the recorded compliance even if the robot reaches the goal.

The optimizer is episodic, derivative-free policy search. Four generations each draw three Gaussian perturbations and their negatives, retain the two highest-return policies, move the search mean to their midpoint, and shrink the exploration scale by 15%. Eight output-layer parameters are adapted: both biases, plus the three largest-magnitude outgoing weights for each gimbal. The remaining supervised weights are frozen. Seed 17 trains on the actuator-limited task. The top three explored policies are rerun on development seed 23. The highest combined training and development return chooses the RL checkpoint.

## Reproduce on Unity

From the repo root, use `sbatch -o logs/contact-rl-%j.log contact_rl/train.sbatch`. The script uses the existing chassis simulator at `~/wall_street_lab/vertigo` and its `run.sh --python-script` entry point. A new job directory stores all returns in `episodes.jsonl`, checkpoint provenance in `training.json`, the RL checkpoint, and paired evaluation traces. Training episodes allow 2.2 s and evaluations allow the standard 5 s. Each episode ends at the angular target or timeout. The evaluations include seed 17, three held-out noise seeds (41, 73 and 101), and ideal actuators. These seeds test sensor-noise sensitivity at the same 5° starting pose.

Use `python contact_rl/report.py JOB_DIRECTORY` to create `comparison.csv` and a trace plot for the first held-out seed. To run the resulting policy in the native GUI, use `./run.sh D --gui --policy-dir JOB_DIRECTORY/policy` from the simulator directory.

The second search starts from the first search's selected policy and explores four times the initial perturbation width for eight generations. Its six strongest training candidates, the incumbent, and the original compete on combined training and development return. Reproduce with `sbatch -o logs/contact-rl-%j.log contact_rl/train.sbatch --resume-search FIRST_JOB_DIRECTORY/training.json --generations 8 --exploration 4 --finalists 6 --search-seed 2031`. Submit from the checkout root. Set `VERTIGO_SIM_DIR` to use another installation of the same simulator.

## Qualification across actuator profiles

The actuator-limited specialist can overfit its actuator delays. A final search checks the specialist and two other high-return training candidates at five interpolation fractions from the original network (0.2 to 1.0) plus the original itself. All qualification runs use measured PhysX loads at the same task and 5 s horizon. Candidates must reach vertical without collision or excessive out-of-plane rotation under **both** ideal and limited actuators. Among the highest combined-contact candidates, a second limited run on development seed 23 contributes to the selection score. The final comparison reruns the original and selected policies on three fresh limited-actuator seeds (53, 79 and 113). Reproduce this stage with `sbatch -o logs/contact-rl-%j.log contact_rl/train.sbatch --cross-profile SECOND_JOB_DIRECTORY`.
