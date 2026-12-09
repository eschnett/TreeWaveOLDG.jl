#!/bin/bash
#SBATCH --partition=debugq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --exclusive
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --job-name=m7-instant
#SBATCH --output=/mnt/beegfs/eschnetter/claude/m7-instant-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
run=/mnt/beegfs/eschnetter/claude/m7-instant/"$SLURM_JOB_ID"
. bin/symmetry/simwatch.sh
simwatch_begin "$run" "M7 instantaneous split" 1
simwatch_stage "$*"
export OPENBLAS_NUM_THREADS=1 JULIA_NUM_PRECOMPILE_TASKS=4
srun --cpu-bind=none "$HOME/.juliaup/bin/julia" -t "${SLURM_CPUS_PER_TASK},0" --project=. "$@" > "$run/rows.tsv"
