#!/bin/bash
# pretrain -> contact rl -> ppo -> demo videos. submit from final/:  mkdir -p logs && sbatch run.sbatch
# smoke test:  sbatch --time=00:20:00 run.sbatch 20
#SBATCH --job-name=wall-street-final
#SBATCH --account=pi_ml_olin_edu
#SBATCH --partition=gpu-preempt,gpu
#SBATCH --constraint=sm_75|sm_80|sm_86|sm_89|sm_90
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
hostname; date; nvidia-smi -L
module load ffmpeg/7.0.2 || true  # for mp4 demos, falls back to gif
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
OUT=${OUT:-/work/pi_ml_olin_edu/prem/vertigo_runs/final-$SLURM_JOB_ID}
source "${VENV:-/work/pi_ml_olin_edu/prem/wall_street_measured/.venv}/bin/activate"
which python && python --version

# stages that already finished are skipped, so a crashed run can be resumed with OUT=<old folder>
[ -f $OUT/pretrain/gimbal_policy.pt ] || python pretrain.py --out $OUT/pretrain
[ -f $OUT/contact_rl/gimbal_policy.pt ] || python contact_rl.py --pretrained $OUT/pretrain/gimbal_policy.pt --output $OUT/contact_rl
[ -f $OUT/drive_rl/model_final.pt ] || python drive_rl.py --teacher $OUT/contact_rl/gimbal_policy.pt --output $OUT/drive_rl --iterations "${1:-1000}"
python record.py --run $OUT
echo "done: $OUT"; date
