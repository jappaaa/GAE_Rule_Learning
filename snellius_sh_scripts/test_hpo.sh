#!/bin/bash
#SBATCH --partition=rome
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:10:00
#SBATCH --mail-type=BEGIN,END
#SBATCH --mail-user=jasper.abbes@student.uva.nl

# Usage: sbatch run_experiment.sh <python_script> [optional_args]

# Check if script argument is provided
if [ -z "$1" ]; then
    echo "Error: No Python script specified"
    echo "Usage: sbatch run_experiment.sh <python_script> [optional_args]"
    exit 1
fi

PYTHON_SCRIPT="$1"
shift  # Remove first argument, keep the rest for passing to Python script

# Extract script name for job naming
SCRIPT_NAME=$(basename "$PYTHON_SCRIPT" .py)

#SBATCH --job-name=${SCRIPT_NAME}
#SBATCH --output=HPO_logs/slurm_${SCRIPT_NAME}_%j.out
#SBATCH --error=HPO_logs/slurm_${SCRIPT_NAME}_%j.err


#This file was used to test the exact behavior of snellius. It confirms the suspicion
#that the after the first shell command/whiteline/comment, no more #SBATCH commands
#are interpreted and therefore the original example used contained a bug, i.e.,
#the last three slurm commands were ignored

# Create output directory if it doesn't exist
mkdir -p out
mkdir -p HPO_logs

echo "========================================"
echo "Job Information"
echo "========================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Node: $(hostname)"
echo "Started at: $(date)"
echo "Python script: $PYTHON_SCRIPT"
echo "Additional args: $@"
echo "========================================"
echo ""

# Load required modules (adjust for your cluster)
echo "Loading modules..."
module purge
module load 2025
module load Anaconda3/2025.06-1

# Activate conda environment
echo "Activating gae_env..."
source activate gae_env

# Verify environment
echo ""
echo "Environment Information:"
echo "Python: $(which python)"
python --version
echo ""

# Check GPU availability
#echo "GPU Information:"
#echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
#nvidia-smi --query-gpu=name,memory.total,memory.free,compute_cap,driver_version --format=csv
#echo ""

# SLURM copies the script to a staging dir before running it, so BASH_SOURCE[0]
# resolves there instead of the project. SLURM_SUBMIT_DIR is the directory where
# sbatch was called from, which must be the project root.
SCRIPT_DIR="$SLURM_SUBMIT_DIR"
cd "$SCRIPT_DIR" || exit 1
echo "Working directory: $(pwd)"

# Set PYTHONPATH
export PYTHONPATH="$SCRIPT_DIR:$PYTHONPATH"
echo "PYTHONPATH: $PYTHONPATH"
echo ""

# PyTorch memory optimization
#export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
#echo "PYTORCH_CUDA_ALLOC_CONF: $PYTORCH_CUDA_ALLOC_CONF"
#echo ""


echo "========================================"
echo "Starting Experiment"
echo "========================================"
echo ""

# Build absolute path without relying on realpath (which fails if file not yet visible)
PYTHON_SCRIPT_ABS="$SCRIPT_DIR/$PYTHON_SCRIPT"
if [ ! -f "$PYTHON_SCRIPT_ABS" ]; then
    echo "Error: script not found at $PYTHON_SCRIPT_ABS"
    echo "SCRIPT_DIR=$SCRIPT_DIR"
    echo "PYTHON_SCRIPT=$PYTHON_SCRIPT"
    exit 1
fi
srun python "$PYTHON_SCRIPT_ABS" "$@"

EXIT_CODE=$?

echo ""
echo "========================================"
echo "Job Completed"
echo "========================================"
echo "Exit code: $EXIT_CODE"
echo "Finished at: $(date)"
echo "========================================"

exit $EXIT_CODE