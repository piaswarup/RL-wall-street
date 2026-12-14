#!/bin/bash
# pretrain -> contact rl -> clone into ppo actor -> ppo. submit from final/:  mkdir -p logs && sbatch run.sbatch
# smoke test:  sbatch --time=00:20:00 run.sbatch 20
#SBATCH --job-name=wall-street-final
#SBATCH --account=pi_ml_olin_edu
#SBATCH --partition=gpu-preempt,gpu
#SBATCH --constraint=sm_75|sm_80|sm_86|sm_89|sm_90
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
hostname; date; nvidia-smi -L
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
FINAL=$SLURM_SUBMIT_DIR
export PYTHONPATH=$FINAL/../src  # use this repo's env, not the copy installed in the venv
OUT=${OUT:-/work/pi_ml_olin_edu/prem/vertigo_runs/final-$SLURM_JOB_ID}
source "${VENV:-/work/pi_ml_olin_edu/prem/wall_street_measured/.venv}/bin/activate"
which python && python --version

python $FINAL/pretrain.py --out $OUT/pretrain
python $FINAL/contact_rl.py --pretrained $OUT/pretrain/gimbal_policy.pt --output $OUT/contact_rl
python $FINAL/drive_rl.py --teacher $OUT/contact_rl/gimbal_policy.pt --output $OUT/drive_rl/model_0.pt
cd $OUT && isaaclab train --task WallStreet-Wall-Climb-Direct --num_envs 2048 --max_iterations "${1:-1000}" \
  --seed 2026 --checkpoint $OUT/drive_rl/model_0.pt physics=newton_mjwarp
echo "done: $OUT"; date
