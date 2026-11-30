#!/bin/bash
# Chain: pretrain -> solve -> (sens init_alloc x kappa, sens Afloor x financial_inst) -> surf
cd /scratch/gl3048/K-ETS/operation_research
P=$(sbatch --parsable --time=00:30:00 --mem=16G run_mc_rung3.sh pretrain)
S=$(sbatch --parsable --dependency=afterok:$P run_mc_rung3.sh solve)
G1=$(sbatch --parsable --dependency=afterok:$S --time=03:00:00 run_mc_rung3.sh sens init_alloc kappa)
G2=$(sbatch --parsable --dependency=afterok:$S --time=03:00:00 run_mc_rung3.sh sens Afloor financial_inst)
F=$(sbatch --parsable --dependency=afterok:$G1:$G2 --time=00:30:00 --mem=16G run_mc_rung3.sh surf)
echo "pretrain $P  solve $S  sens $G1 $G2  surf $F"
