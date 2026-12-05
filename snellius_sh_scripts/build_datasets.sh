#!/bin/bash
#SBATCH --partition=rome
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --job-name=build_datasets
#SBATCH --output=build_datasets_output_%j.log
#SBATCH --error=build_datasets_error_%j.err

set -e

echo "=== Dataset Build Started ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Working directory: $(pwd)"
echo "Date: $(date)"
echo ""

# load modules
module purge
module load 2025
module load Anaconda3/2025.06-1

# activate project environment
source activate gae_env

# Redirect the Hugging Face cache (used by DiTEC-WDN) to scratch, instead of filling the home dir 
export HF_HOME=/scratch-shared/jabbes/GAE_Rule_Learning/hf_cache

# run the dataset building script, if datasets already present on snellius no reprocessing is performed, if changes are made
# and reprocessing is required, first delete the processed folder of that dataset from snellius
python build_datasets.py --data-root /scratch-shared/jabbes/GAE_Rule_Learning/data

echo ""
echo "=== Dataset Build Completed ==="
echo "Date: $(date)"
