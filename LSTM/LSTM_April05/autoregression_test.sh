#!/bin/bash
#SBATCH --job-name=lstm_lightning    # Job name
#SBATCH --mail-type=ALL              # Mail events (NONE, BEGIN, END, FAIL, ALL)
#SBATCH --mail-user=vbhole@ufl.edu    # Where to send mail
#SBATCH --ntasks=1                   # Run a single task
#SBATCH --cpus-per-task=8            # Number of CPU cores per task
#SBATCH --mem=48gb                   # Job memory request
#SBATCH --time=36:00:00              # Time limit hrs:min:sec
#SBATCH --output=/blue/iruchkin/vbhole/Seq_length_model_data/test_autoregression/lstm_lightning_test_%j.log  # Standard output and error log
#SBATCH --partition=gpu              # Use GPU partition
#SBATCH --gpus=1                    # Request 3 GPUs
#SBATCH --account=iruchkin           # Account to charge resources to

# Print node information
echo "Job running on $(hostname)"
echo "Available GPUs:"
nvidia-smi

# Load required modules
module load conda

# Activate your conda environment
conda activate lstm_ca

# Navigate to your working directory
cd /home/vbhole/SequencePredictionLSTM

# Add after activating conda environment
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('Number of GPUs:', torch.cuda.device_count())"

# Run the hyperparameter optimization
python autoregression_test.py

# Print job completion information
echo "Job completed at $(date)"