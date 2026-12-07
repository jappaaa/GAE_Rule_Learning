#!/bin/bash
#SBATCH --partition=gpu_mig
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=9
#SBATCH --time=12:00:00
#SBATCH --mail-type=BEGIN,END
#SBATCH --mail-user=jasper.abbes@student.uva.nl

# Usage (must be run with sbatch from the project root, e.g.
# `sbatch --job-name=... snellius_sh_scripts/run_hpo.sh ...` from ~/GAE_Rule_Learning):
#   sbatch --job-name=<name> --output=HPO_logs/slurm_%x_%j.out --error=HPO_logs/slurm_%x_%j.err \
#       run_hpo.sh <python_script> --dataset-name <dataset_name> [other_method_specific_args...]
#
# <python_script> is the method's HPO entry point: hpo.py for GAE, or the
# equivalent optimize.py under baselines/<method>/ for the other methods.
# Should be the path from the project root. --dataset-name and any other
# arguments are forwarded as-is to that script; which extra arguments are
# accepted depends on the method. --data-root is always added automatically
# (see DATA_ROOT below) -- pass your own --data-root here only to override it.
#
# --job-name/--output/--error must be passed on the sbatch command line, not
# as #SBATCH lines in this script: sbatch only parses #SBATCH directives that
# appear before the first executable line, and the script/dataset name isn't
# known until $1 is read at runtime, so a dynamic #SBATCH line here would
# silently be ignored. %x in --output/--error expands to the --job-name value.

# Check if script argument is provided
if [ -z "$1" ]; then
    echo "Error: No Python script specified"
    echo "Usage: sbatch --job-name=<name> run_hpo.sh <python_script> --dataset-name <dataset_name> [other_args...]"
    exit 1
fi

PYTHON_SCRIPT="$1"
shift  # Remove first argument, keep the rest for passing to Python script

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
echo "GPU Information:"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=name,memory.total,memory.free,compute_cap,driver_version --format=csv
echo ""

# SLURM_SUBMIT_DIR is the directory sbatch was called from, i.e. the project
# root (if job script is run correctly, see usage note above). cd'ing into it explicitly, 
# rather than relying on SLURM's default working directory, fails in case directory was ever changed
PROJECT_ROOT="$SLURM_SUBMIT_DIR"
cd "$PROJECT_ROOT" || exit 1
echo "Working directory: $(pwd)"

# Set PYTHONPATH so `from src... import ...` resolves even for entry scripts
# that live outside the project root (e.g. baselines/<method>/optimize.py)
export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"
echo "PYTHONPATH: $PYTHONPATH"
echo ""

# PyTorch memory optimization, tries to reduce memory fragmentation
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "PYTORCH_CUDA_ALLOC_CONF: $PYTORCH_CUDA_ALLOC_CONF"
echo ""

echo "========================================"
echo "Starting Experiment"
echo "========================================"
echo ""

# Build absolute path without relying on realpath (which fails if file not yet visible)
PYTHON_SCRIPT_ABS="$PROJECT_ROOT/$PYTHON_SCRIPT"
if [ ! -f "$PYTHON_SCRIPT_ABS" ]; then
    echo "Error: script not found at $PYTHON_SCRIPT_ABS"
    echo "PROJECT_ROOT=$PROJECT_ROOT"
    echo "PYTHON_SCRIPT=$PYTHON_SCRIPT"
    exit 1
fi

# Same scratch data root for every job submitted with this script -- added automatically so it
# never has to be retyped (and never silently falls back to the Python scripts' local 'data/'
# default). Placed before "$@" so an explicit --data-root in the forwarded args overrides it
# (argparse keeps the last occurrence of a repeated flag). 
DATA_ROOT="/scratch-shared/jabbes/GAE_Rule_Learning/data"   # adjust to own data folder location
srun python "$PYTHON_SCRIPT_ABS" --data-root "$DATA_ROOT" "$@"

EXIT_CODE=$?

echo ""
echo "========================================"
echo "Job Completed"
echo "========================================"
echo "Exit code: $EXIT_CODE"
echo "Finished at: $(date)"
echo "========================================"

exit $EXIT_CODE