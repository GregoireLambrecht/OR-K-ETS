#!/bin/bash
#SBATCH --account=torch_pr_567_general
#SBATCH --nodes=1 --ntasks-per-node=1 --mem=48G --cpus-per-task=4
#SBATCH --output=/scratch/gl3048/K-ETS/operation_research/logs/seed_%x_%j.out
#SBATCH --error=/scratch/gl3048/K-ETS/operation_research/logs/seed_%x_%j.err
# One step of the per-seed pipeline (submitted by submit_seed.sh, which sets the time and the GPU).
#   STEP=train JOB=job1|job2|job3|job1-adapt1 SEED=.. K=.. CHUNK=..   FP iterations (resumes; stops after CHUNK new ones)
#   STEP=trainfigs JOB=..                                  convergence + price-path figures of the training run
#   STEP=audit JOB=job1|job2 SCEN="i j .."                 PMFG specialist audit of these scenarios
#   STEP=audit_merge JOB=..                                merge (clip at 0) + the per-type figure
#   STEP=job3_exact | job3_lp                              exact LP best response / price distance to the LP
#   STEP=euler                                             Euler residuals on the prior (full + last LAST)
#   STEP=bank JOB=job1|job2 GROUP=heat|major_x|major_s|paths
#   STEP=plot                                              per-seed figures (CPU)
module purge; module load anaconda3/2025.06
eval "$(conda shell.bash hook)"; conda activate /scratch/gl3048/K-ETS/penv
cd /scratch/gl3048/K-ETS/operation_research
set -o pipefail
SEED=${SEED:?}; STEP=${STEP:?}; SMOKE=${SMOKE:-0}
ROOT=${ROOT:-results_majmin}; SD=$ROOT/seed$SEED; DATA=$SD/data; R=$SD/$JOB
mkdir -p $DATA $SD/figs
export KETS_K_MAX=256       # mixture buffer: must exceed K (job 3 has K = 200; the default is 200)
echo "seed $SEED step $STEP job ${JOB:-} group ${GROUP:-} smoke $SMOKE | $(date) | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | tr '\n' ' ')"

TRUNC1="--levels c 0.35 0.47 0.59 0.71 0.83 0.95 --levels s 0.10 0.26 0.42 0.58 0.74 0.90 \
--levels Afloor 1 3.6 6.2 8.8 11.4 14 --levels mm_share 0.05 0.13 0.21 0.29 0.37 0.45 --levels kappa 1.5 2.3 3.1 3.9 4.7 5.5"
JOB3BOX="--levels c 0.35 0.46 0.57 0.68 0.79 0.90 --levels mm_share 0.05 0.13 0.21 0.29 0.37 0.45"
if [ "$SMOKE" = 1 ]; then
  TRAIN_SMALL="--bank 512 --iters 200 --iters-major 100 --batch 32 --batch-major 8 --verify-samples 20 --fixed-samples 10 --eval-samples 8 --mm-steps 200"
  AUDIT_SMALL="--iters 50 --iters-major 25 --bank 512 --S 16 --reps 1"; REPS="--reps 1"; DROP=1; LAST=2; S_BANK=64; EX_S="--S 16"
else
  TRAIN_SMALL=""; AUDIT_SMALL="--S 400"; REPS=""; DROP=100; LAST=50; S_BANK=1024; EX_S=""
fi

env_jobs12() {
  export KETS_LAYOUT=v5 KETS_C_MIN=0.3 KETS_C_MAX=1.0 KETS_S_MIN=0 KETS_S_MAX=1
  export KETS_FLOOR_MIN=0 KETS_FLOOR_MAX=15 KETS_MM_MIN=0 KETS_MM_MAX=0.5 KETS_KAPPA_MIN=1 KETS_KAPPA_MAX=6
  unset KETS_DETERMINISTIC KETS_NO_MAJOR KETS_PENALTY KETS_CAP_F_MULT KETS_CTX_REF KETS_A_CEIL
}
env_job3() {
  export KETS_LAYOUT=v5 KETS_DETERMINISTIC=1 KETS_NO_MAJOR=1 KETS_PENALTY=fixed KETS_CAP_F_MULT=2.5 KETS_A_CEIL=100
  export KETS_C_MIN=0.30 KETS_C_MAX=0.99 KETS_S_MIN=0 KETS_S_MAX=0
  export KETS_FLOOR_MIN=0 KETS_FLOOR_MAX=0 KETS_MM_MIN=0 KETS_MM_MAX=0.5 KETS_KAPPA_MIN=60 KETS_KAPPA_MAX=80
  export KETS_CTX_REF="0.645 0 0 0.25 70"
}
trained() {   # the run has all K iterations
  python3 -c "import json,sys; p=json.load(open('$1/progress.json')); sys.exit(0 if len(p['records'])>=p['K'] else 1)" \
    || { echo "TRAINING OF $1 NOT FINISHED"; exit 1; }
}

case $STEP in
train)
  [ $JOB = job3 ] && env_job3 || env_jobs12
  EXTRA=""
  case $JOB in
    job2) EXTRA="--major-price-taker" ;;
    job1-adapt1)
      export KETS_PRIOR_EDGE=0
      EXTRA="--adaptive-sampling"
      ;;
  esac
  BANK=65536; [ $JOB = job3 ] && BANK=16384
  python3 -u main_majmin.py --rung 3 --fresh-br --clear-iters 24 --t-grid 100 --n-sim 50 --seed $SEED \
    --model-dir $R --nb-policy $K --bank $BANK --max-new-iters ${CHUNK:-0} $EXTRA $TRAIN_SMALL ;;
trainfigs)
  trained $R
  for b in prior ref; do python3 -u plot_mc_convergence.py --run-dir $R --block $b; done
  if [ $JOB != job3 ]; then python3 -u plot_mc_price_paths.py --run-dir $R --block ref; fi ;;
audit)
  trained $R
  python3 -u pmfg_profiles.py --run-dir $R --out $DATA/audit_$JOB --mixture full --design oat \
    --restart-if negative $TRUNC1 $AUDIT_SMALL --scenarios $SCEN ;;
audit_merge)
  JAX_PLATFORMS=cpu python3 -u pmfg_profiles.py --run-dir $R --out $DATA/audit_$JOB --merge --clip-zero --design oat \
    $TRUNC1 $AUDIT_SMALL ;;
job3_exact)
  trained $R
  python3 -u job3_exact_exploitability.py --run-dir $R --out $DATA/job3_exact_drop100 --design oat \
    --drop-first $DROP $JOB3BOX $REPS $EX_S ;;
job3_lp)
  trained $R
  python3 -u job3_lp_compare.py --run-dir $R --out $DATA/job3_lp_drop100 --design oat --drop-first $DROP \
    --c-range 0.35 0.90 --mm-range 0.05 0.45 $REPS ;;
euler)
  trained $R
  python3 -u euler_residual.py --run-dir $R --blocks prior --out $DATA/euler && \
  python3 -u euler_residual.py --run-dir $R --blocks prior --last $LAST --out $DATA/euler ;;
bank)
  trained $R
  python3 -u market_bank.py --run-dir $R --group $GROUP --S $S_BANK --out $DATA ;;
plot)
  export JAX_PLATFORMS=cpu
  mkdir -p $SD/figs/exploit_job1 $SD/figs/exploit_job2
  python3 -u plot_seed.py --seed-dir $SD
  python3 -u paper_exploit_figs.py --run-dir $SD/job1 --audit $DATA/audit_job1 --out $SD/figs/exploit_job1
  python3 -u paper_exploit_figs.py --run-dir $SD/job2 --audit $DATA/audit_job2 --out $SD/figs/exploit_job2
  python3 -u job3_lp_figure.py --lp $DATA/job3_lp_drop100 --exact $DATA/job3_exact_drop100 --out $SD/figs/job3_lp_exploit
  for f in $DATA/euler/euler_prior.p?? $DATA/euler/euler_prior_last$LAST.p??; do cp $f $SD/figs/; done ;;
*) echo "unknown STEP $STEP"; exit 2 ;;
esac
rc=$?
echo "exit: $rc  finished: $(date)"
exit $rc
