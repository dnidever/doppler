#!/bin/bash
#SBATCH --job-name=dop_valid
#SBATCH --array=0-39
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=4:00:00
#SBATCH --requeue
#SBATCH --output=valid_%a.log
# Run all fits of the science validation, see README.md.
#   sbatch <site options> run_validation.sbatch REPOSITORY WORKDIR [PYTHON]
# Finished fits are skipped, so this can be submitted again after a problem.
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2
export PYTHONPATH=$1
${3:-python} $1/validation/run_validation.py run $2 $SLURM_ARRAY_TASK_COUNT $SLURM_ARRAY_TASK_ID
