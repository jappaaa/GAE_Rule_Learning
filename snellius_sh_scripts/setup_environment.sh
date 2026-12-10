#!/bin/bash
#SBATCH --partition=gpu_mig
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --job-name=setup_environment
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=9
#SBATCH --time=02:00:00
#SBATCH --output=setup_output_%j.log
#SBATCH --error=setup_error_%j.err


# stop executing when error occurs
set -e

echo "=== Environment Setup Started ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Working directory: $(pwd)"
echo "Date: $(date)"
echo ""

# Load required modules (adjust for your cluster)
echo "Loading modules..."
module purge
module load 2025
module load Anaconda3/2025.06-1

# Display loaded modules
echo "Loaded modules:"
module list
echo ""

# Accept conda Terms of Service
echo "Accepting conda Terms of Service..."
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r

# Create conda environment (idempotent -- conda create errors out, aborting this script via "set -e",
# if the env already exists, so this script can be safely resubmitted later, e.g. to rebuild the
# RuleNaps venv below after a requirements.txt change, without redoing the main environment)
echo "Creating conda environment 'gae_env'..."
conda env list | grep -q "^gae_env " || conda create -n gae_env python=3.12 -y

# RuleNaps (baselines/rulenaps/) is gitignored and transferred separately via scp/rsync -- this step
# must run after that manual transfer, since it installs into baselines/rulenaps/requirements.txt.
# Uses a conda env only to get a Python 3.9 interpreter for the venv -- this env must NOT be removed
# afterward: venv never copies the standard library, only the executable, so the venv keeps depending
# on this env's lib/python3.9 (via pyvenv.cfg's "home") for every future run, not just at creation time.
# Runs here, before gae_env is activated: once gae_env's bin/ is on PATH, conda's own launcher script
# resolves "python3" via PATH instead of its own interpreter and breaks (gae_env has no conda package).
echo ""
echo "=== Creating RuleNaps Python 3.9 venv ==="
conda env list | grep -q "^rulenaps_bootstrap " || conda create -n rulenaps_bootstrap python=3.9 -y
rm -rf baselines/rulenaps/.venv
conda run -n rulenaps_bootstrap python -m venv baselines/rulenaps/.venv
baselines/rulenaps/.venv/bin/pip install --upgrade pip
baselines/rulenaps/.venv/bin/pip install -r baselines/rulenaps/requirements.txt
echo "RuleNaps venv torch:"
baselines/rulenaps/.venv/bin/python -c "import torch; print(torch.__version__); print('CUDA available:', torch.cuda.is_available())"

# Activate environment
echo "Activating environment..."
source activate gae_env

# Verify Python version
echo "Python version:"
python --version
echo ""

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo "Installing dependencies from requirements.txt..."
pip install -r requirements.txt

# Verify key packages
echo ""
echo "=== Verifying Installation ==="
python -c "
import sys
print(f'Python: {sys.version}')

try:
    import torch
    print(f'PyTorch: {torch.__version__}')
    print(f'CUDA available: {torch.cuda.is_available()}')
    if torch.cuda.is_available():
        print(f'CUDA version: {torch.version.cuda}')
        print(f'GPU: {torch.cuda.get_device_name(0)}')
except ImportError as e:
    print(f'PyTorch not installed: {e}')

try:
    import pandas as pd
    print(f'Pandas: {pd.__version__}')
except ImportError as e:
    print(f'Pandas not installed: {e}')

try:
    import numpy as np
    print(f'NumPy: {np.__version__}')
except ImportError as e:
    print(f'NumPy not installed: {e}')

try:
    import sklearn
    print(f'Scikit-learn: {sklearn.__version__}')
except ImportError as e:
    print(f'Scikit-learn not installed: {e}')
"
echo "Check that supported CUDA version is higher/equal to the one of torch"
nvidia-smi

echo ""
echo "=== Environment Setup Completed ==="
echo "Date: $(date)"
echo ""
echo "To use this environment in your jobs, add to your job script:"
echo "  module load 2025"
echo "  module load Anaconda3/2025.06-1"
echo "  source activate gae_env"