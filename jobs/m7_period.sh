#!/bin/bash
#SBATCH --account=def-eschnett
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=192
# Positional arguments are run name, hdiv, checkpoint wall seconds,
# previous job ID or new, end time (96.5 for five periods, 44
# for one, 8 for sensitivities), then --degree-width, --finest or
# --window if needed. Five periods default to the M7 baseline.
# Stage this beside Project.toml, the original Trillium M7 manifest,
# src/, bin/, ext/, and SimWatch's slurm-status.sh before submitting.
# On Fir and Nibi also request --exclusive --mem=0 and put the site
# name (fir or nibi) in the staged directory's m7-site file.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
name=$1
hdiv=$2
seconds=$3
resume=$4
endtime=$5
shift 5
case "$endtime" in
  96.5)
    [[ ( $# == 0 || ( $# == 1 && $1 == --degree-width=3 ) ) && $hdiv =~ ^(4|6|8)$ ]] || {
      echo "five periods require hdiv 4, 6 or 8 and --degree-width=3" >&2
      exit 1
    }
    study=tw-m7-five-dec14
    args=(--m7-baseline --hdiv="$hdiv") ;;
  44|8)
    study=tw-m7-period-dec12
    args=(--levels=3 --w0=4 --R1=100 --hshell=1 --rx1=200 --rx2=210 --tend="$endtime" --every=1 --inspiral --instantaneous --truncate-first --relative-proxy --accepted-forces --hdiv="$hdiv") ;;
  *) echo "expected an end time of 96.5, 44 or 8" >&2; exit 1 ;;
esac
dir="$SCRATCH/claude/$study/$name/$SLURM_JOB_ID"
source bin/symmetry/simwatch.sh
source slurm-status.sh
simwatch_begin "$dir" "M7 $name" 1
trap 'simwatch_terminated "$dir"; exit 143' TERM
simwatch_stage "M7 $name to t=$endtime"
export SLURM_EXPORT_ENV=ALL JULIA_EXCLUSIVE=1 OPENBLAS_NUM_THREADS=1 JULIA_PKG_OFFLINE=true
site=trillium
if [[ -f m7-site ]]; then read -r site < m7-site; fi
case "$site" in
  trillium)
    julia="$HOME/claude/m7-juliaup-1.13.4/juliaup/julia-1.13.4+0.x64.linux.gnu/bin/julia"
    depot="$HOME/claude/studies/m7-instant-e9f3e07/depot-default" ;;
  fir|nibi)
    julia="$HOME/claude/julia-1.13.4-$site/bin/julia"
    depot="$HOME/.julia" ;;
  *) echo "Unknown site $site" >&2; exit 1 ;;
esac
export JULIA_DEPOT_PATH="$dir/depot:$PWD/depot:$depot:" JULIA_NUM_PRECOMPILE_TASKS=8
mkdir -p "$dir/depot"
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
