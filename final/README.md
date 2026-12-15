# Final pipeline

Everything needed to reproduce the controller is in this folder.

| File | What it is |
|---|---|
| `env.py` | The Isaac Lab task (copied from the repo's `WallStreet-Wall-Climb-Direct`): actions, physics step, observations, rewards, episode ends, resets |
| `env_cfg.py` | Its settings: robot, scene, timing, sensors, start modes, reward weights, PPO settings |
| `robot.usda` | The robot model (measured mass and CAD geometry) |
| `pretrain.py` | Stage 1: a physics-based teacher (PD control with SLSQP, solved on the flip model) labels flip states, and a small MLP learns to copy it |
| `contact_rl.py` | Stage 2: fine-tunes the MLP on mid-flip starts so both the wall and floor wheels carry at least 5 N |
| `drive_rl.py` | Stage 3: clones the MLP into the PPO actor, then trains PPO on driving to the wall, flipping, climbing and holding |
| `physics_tests.py` | Five checks that the simulated robot falls, climbs, slides, rolls and tilts as physics says it should (no trained model) |
| `record.py` | Runs the trained networks and saves side-view demo videos plus success counts |
| `evaluate.py` | Checks the env, then tests each task on 100 robots: `python evaluate.py --run <results folder>` (needs a GPU job) |
| `run.sbatch` | Runs all three stages on Unity, then `record.py`. Stages that already finished are skipped if you resume with `OUT=<old folder>` |

Run all stages on Unity (about 20 min on 1 GPU):

```bash
cd final && mkdir -p logs && sbatch run.sbatch
```

Results go to `/work/pi_ml_olin_edu/prem/vertigo_runs/final-<jobid>/{pretrain,contact_rl,drive_rl,demos}`.
