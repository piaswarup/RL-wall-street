#!/bin/bash
# pretrain -> contact rl -> ppo. submit from final/:  mkdir -p logs && sbatch run.sbatch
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
OUT=${OUT:-/work/pi_ml_olin_edu/prem/vertigo_runs/final-$SLURM_JOB_ID}
source "${VENV:-/work/pi_ml_olin_edu/prem/wall_street_measured/.venv}/bin/activate"
which python && python --version

python pretrain.py --out $OUT/pretrain
python contact_rl.py --pretrained $OUT/pretrain/gimbal_policy.pt --output $OUT/contact_rl
python drive_rl.py --teacher $OUT/contact_rl/gimbal_policy.pt --output $OUT/drive_rl --iterations "${1:-1000}"
echo "done: $OUT"; date
