#!/bin/bash
#SBATCH --job-name=lstm_lightning    # Job name
#SBATCH --mail-type=ALL              # Mail events (NONE, BEGIN, END, FAIL, ALL)
#SBATCH --mail-user=snadiminti@ufl.edu    # Where to send mail
#SBATCH --ntasks=1                   # Run a single task
#SBATCH --cpus-per-task=8            # Number of CPU cores per task
#SBATCH --mem=64gb                   # Job memory request
#SBATCH --time=24:00:00              # Time limit hrs:min:sec
#SBATCH --output=lstm_lightning_%j.log  # Standard output and error log
#SBATCH --partition=gpu              # Use GPU partition
#SBATCH --gres=gpu:a100:1
#SBATCH --account=iruchkin           # Account to charge resources to

# Print node information
echo "Job running on $(hostname)"
echo "Available GPUs:"
nvidia-smi

# Show which GPU(s) SLURM gave you
echo "Allocated GPU(s): $CUDA_VISIBLE_DEVICES"

# Load required modules
module load conda

# Activate your conda environment
conda activate lstm_ca

# Navigate to your working directory
cd /home/snadiminti/APRIL_21/ninput2000_2

# Add after activating conda environment
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('Number of GPUs:', torch.cuda.device_count())"

# Run the hyperparameter optimization
python 2_lstml_apr21.py --sequence_length 113 --batch_size 44 --num_epochs 10 --learning_rate 0.00002132284342537658 --hidden_size 75 --num_layers 2 --prediction_horizon 2000 --fast_debug

# Print job completion information
echo "Job completed at $(date)"