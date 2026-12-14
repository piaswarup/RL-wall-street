# Final pipeline

All stages use the repo's existing Isaac Lab task, `WallStreet-Wall-Climb-Direct` (in `src/`).

1. `pretrain.py`: a physics-based teacher (PD control with SLSQP, solved on the flip model) labels random flip states. A small MLP learns to copy its gimbal angles.
2. `contact_rl.py`: fine-tunes the MLP on mid-flip starts so that the wall and floor wheels each carry at least 5 N during the flip-up.
3. `drive_rl.py` + `isaaclab train`: clones the MLP into the PPO actor, then trains PPO on driving to the wall, flipping, climbing and holding.

Run all stages on Unity (about 20 min):

```bash
cd final && mkdir -p logs && sbatch run.sbatch
```

Results go to `/work/pi_ml_olin_edu/prem/vertigo_runs/final-<jobid>/`.
