#!/bin/bash
# Submit the whole per-seed pipeline as many small SLURM jobs chained by dependencies.
#   ./submit_seed.sh SEED                 production: jobs 1/2/3 at K = 100/150/200, audits, data, figures
#   SMOKE=1 ./submit_seed.sh SEED         K = 3 and tiny budgets everywhere (tests the pipeline)
#   ONLY="bank euler plot" ./submit_seed.sh 42    only these stages, on runs already trained
#   (smoke outputs go to results_majmin_smoke/seed<SEED>/)
# Stages: train (chunks, then trainfigs) audit job3 euler bank plot. Outputs: results_majmin/seed<SEED>/.
set -e
cd /scratch/gl3048/K-ETS/operation_research
SEED=${1:?usage: submit_seed.sh SEED}; SMOKE=${SMOKE:-0}; ONLY=${ONLY:-"train audit job3 euler bank plot"}
mkdir -p logs
if [ "$SMOKE" = 1 ]; then
  export ROOT=${ROOT:-results_majmin_smoke}     # never mixed with the production runs
  K=(3 3 3); CHUNK=(2 2 2); T_TRAIN=00:30:00; T_AUDIT=(01:00:00 01:00:00); NSCEN=30; PER=15; T_SMALL=00:20:00
else
  K=(100 150 200); CHUNK=(8 15 40); T_TRAIN=03:30:00; T_AUDIT=(03:00:00 02:00:00); NSCEN=150; PER=5; T_SMALL=00:30:00
fi
has() { [[ " $ONLY " == *" $1 "* ]]; }
sub() {   # sub NAME TIME GPU(0/1) DEPENDENCY VAR=.. ; prints the job id
  local name=$1 time=$2 gpu=$3 dep=$4; shift 4
  local g=""; [ "$gpu" = 1 ] && g="--gres=gpu:1"
  local d=""; [ -n "$dep" ] && d="--dependency=$dep"
  env SEED=$SEED SMOKE=$SMOKE "$@" sbatch --parsable --job-name=s${SEED}_$name --time=$time $g $d seed_step.sh
}
declare -A LAST
for i in 0 1 2; do
  JOB=job$((i + 1)); LAST[$JOB]=""
  has train || continue
  n=$(( (K[i] + CHUNK[i] - 1) / CHUNK[i] )); prev=""
  for c in $(seq 1 $n); do
    prev=$(sub ${JOB}_tr$c $T_TRAIN 1 "${prev:+afterany:$prev}" STEP=train JOB=$JOB K=${K[i]} CHUNK=${CHUNK[i]})
  done
  LAST[$JOB]=$prev
  sub ${JOB}_trfig 00:20:00 1 "afterany:$prev" STEP=trainfigs JOB=$JOB > /dev/null
  echo "$JOB: $n training chunks of ${CHUNK[i]} iterations (K=${K[i]}), last $prev"
done
dep() { [ -n "${LAST[$1]}" ] && echo "afterany:${LAST[$1]}" || echo ""; }
PLOT_DEPS=""
add() { PLOT_DEPS="$PLOT_DEPS:$1"; }
if has audit; then
  for i in 0 1; do
    JOB=job$((i + 1)); ids=""
    for s0 in $(seq 0 $PER $((NSCEN - 1))); do
      id=$(sub ${JOB}_au$s0 ${T_AUDIT[i]} 1 "$(dep $JOB)" STEP=audit JOB=$JOB SCEN="$(seq -s ' ' $s0 $((s0 + PER - 1)))")
      ids="$ids:$id"
    done
    m=$(sub ${JOB}_aumerge 00:30:00 0 "afterok$ids" STEP=audit_merge JOB=$JOB); add $m
    echo "$JOB audit: $((NSCEN / PER)) jobs of $PER scenarios, merge $m"
  done
fi
if has job3; then
  add $(sub job3_exact $T_SMALL 1 "$(dep job3)" STEP=job3_exact JOB=job3)
  add $(sub job3_lp $T_SMALL 1 "$(dep job3)" STEP=job3_lp JOB=job3)
fi
has euler && add $(sub euler $T_SMALL 1 "$(dep job1)" STEP=euler JOB=job1)
if has bank; then
  for JOB in job1 job2; do for G in heat major_x major_s paths; do
    add $(sub ${JOB}_$G $T_SMALL 1 "$(dep $JOB)" STEP=bank JOB=$JOB GROUP=$G)
  done; done
fi
if has plot; then
  p=$(sub plot 00:20:00 0 "${PLOT_DEPS:+afterany$PLOT_DEPS}" STEP=plot); echo "plot: $p"
fi
