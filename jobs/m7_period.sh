#!/bin/bash
#SBATCH --account=def-eschnett
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=192
# Positional arguments are run name, hdiv, checkpoint wall seconds,
# previous job ID or new, end time (44 for the comparison, 8 for
# sensitivities), then optional --degree-width, --finest or --window.
# Stage this beside Project.toml, the original Trillium M7 manifest,
# src/, bin/, ext/, and SimWatch's slurm-status.sh before submitting.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
name=$1
hdiv=$2
seconds=$3
resume=$4
endtime=$5
shift 5
case "$endtime" in 44|8) ;; *) echo "expected an end time of 44 or 8" >&2; exit 1 ;; esac
dir="$SCRATCH/claude/tw-m7-period-dec12/$name/$SLURM_JOB_ID"
source bin/symmetry/simwatch.sh
source slurm-status.sh
simwatch_begin "$dir" "M7 $name" 1
trap 'simwatch_terminated "$dir"; exit 143' TERM
simwatch_stage "M7 one period $name"
export SLURM_EXPORT_ENV=ALL JULIA_EXCLUSIVE=1 OPENBLAS_NUM_THREADS=1 JULIA_PKG_OFFLINE=true
export JULIA_DEPOT_PATH="$dir/depot:$PWD/depot:$HOME/claude/studies/m7-instant-e9f3e07/depot-default:"
mkdir -p "$dir/depot"
julia="$HOME/claude/m7-juliaup-1.13.4/juliaup/julia-1.13.4+0.x64.linux.gnu/bin/julia"
args=(--levels=3 --w0=4 --R1=100 --hshell=1 --rx1=200 --rx2=210 --tend="$endtime" --every=1 --inspiral --instantaneous --truncate-first --relative-proxy --accepted-forces --hdiv="$hdiv")
if [[ $resume != new ]]; then args+=(--restart-from="$dir/../$resume/checkpoints"); fi
printf '%s\n' "${args[@]}" "$@" > "$dir/args"
set +e
srun --cpu-bind=none "$julia" -t 192,0 --startup-file=no --project=. bin/binary.jl "${args[@]}" --flux="$dir/flux.tsv" --checkpoint="$dir/checkpoints" --walltime="$seconds" "$@" > "$dir/rows.tsv" 2>"$dir/err"
rc=$?
set -e
if ((rc==3)) && grep -q checkpoint_step "$dir/rows.tsv"; then
  touch "$dir/continue"
  exit 0
fi
exit "$rc"
