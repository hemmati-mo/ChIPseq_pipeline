#!/bin/bash

#SBATCH --job-name=pipeline_v1
#SBATCH -n 8                        # One task per job
##SBATCH --cpus-per-task=1            # One CPU core per task
#SBATCH --time=23:00:00              # Adjust based on expected runtime
#SBATCH --mem=40gb                   # Memory per task
#SBATCH --gres=gpu:1                 # One GPU per task
#SBATCH --error=logFiles/test.err
#SBATCH --output=logFiles/test.out
#SBATCH --partition=DGXA100          # Adjust to your GPU partition
#SBATCH --export=NONE

# Load CUDA and activate the environment
source /etc/profile
module load cuda-11.1.0-gcc-9.3.0-hsatcx2
eval "$(conda shell.bash hook)"
conda activate /mathspace/data01/mathbio_lab/python_environments/rapids

nvidia-smi

echo "ss"

# python ../codes/csv2parquet.py \
#     -i "../../Data/test.csv" \
#     -o "../../Analysis/test.parquet" \
#     -c 500000



