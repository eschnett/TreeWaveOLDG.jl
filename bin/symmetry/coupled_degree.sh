#!/bin/bash
#SBATCH --partition=debugq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --exclusive
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --job-name=coupled-degree
#SBATCH --output=/mnt/beegfs/eschnetter/claude/coupled-degree-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
run=/mnt/beegfs/eschnetter/claude/coupled-degree/"$SLURM_JOB_ID"
. bin/symmetry/simwatch.sh
simwatch_begin "$run" "Coupled binary degree check" 1
simwatch_stage "$*"
export OPENBLAS_NUM_THREADS=1
srun --cpu-bind=none "$HOME/.juliaup/bin/julia" -t "${SLURM_CPUS_PER_TASK},0" --project=. bin/coupled_degree_check.jl "$@" > "$run/rows.tsv"
