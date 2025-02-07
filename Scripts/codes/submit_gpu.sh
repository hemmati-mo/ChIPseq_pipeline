#!/bin/bash

#SBATCH --job-name=pipeline_v1
##SBATCH --array=0-19                 # 20 tasks to process chunks
#SBATCH -n 6                        # One task per job
##SBATCH --cpus-per-task=1            # One CPU core per task
#SBATCH --time=23:00:00              # Adjust based on expected runtime
#SBATCH --mem=40gb                   # Memory per task
#SBATCH --gres=gpu:1                 # One GPU per task
#SBATCH --error=logFiles/%x_%A.err
#SBATCH --output=logFiles/%x_%A.out
#SBATCH --partition=DGXA100          # Adjust to your GPU partition
#SBATCH --export=NONE

# Load CUDA and activate the environment
source /etc/profile
module load cuda-11.1.0-gcc-9.3.0-hsatcx2
eval "$(conda shell.bash hook)"
conda activate /mathspace/data01/mathbio_lab/python_environments/rapids

nvidia-smi


python csv2parquet.py \
    -i "/mathspace/data01/nachiket.shankar001/tmp_2024-11-13/combined_2024-11-05/cols_as_samples/combined_matrices_2024-12-23.csv" \
    -o "/mathbiospace/data01/mohammad.hemmati001/ChIPseq_pipeline/nalysis" \
    -c 500000




