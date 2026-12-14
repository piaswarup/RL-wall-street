#!/bin/bash
#SBATCH -J vertigo-contact-rl
#SBATCH -A pi_ml_olin_edu
#SBATCH -p gpu-preempt,gpu,gpu-preempt-highvram
#SBATCH -C a16|a4000|2080_ti|l4|a40|l40s
#SBATCH --gres=gpu:1
#SBATCH -c 6
#SBATCH --mem=24G
#SBATCH -t 01:30:00
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sim="${VERTIGO_SIM_DIR:-$HOME/wall_street_lab/vertigo}"
"$sim/run.sh" --python-script "$SLURM_SUBMIT_DIR/contact_rl/train.py" --sim-dir "$sim" --output "/work/pi_ml_olin_edu/prem/vertigo_runs/contact-rl-$SLURM_JOB_ID" "$@"
