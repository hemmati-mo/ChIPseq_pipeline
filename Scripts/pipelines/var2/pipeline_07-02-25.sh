#!/bin/bash

#SBATCH --job-name=pipeline
#SBATCH -n 8
#SBATCH --time=23:00:00
#SBATCH --mem=40gb
#SBATCH --gres=gpu:1
#SBATCH --error=logFiles/%x_%A.err
#SBATCH --output=logFiles/%x_%A.out
#SBATCH --partition=DGXA100
#SBATCH --export=NONE

# Load CUDA and activate the environment
source /etc/profile
module load cuda-11.1.0-gcc-9.3.0-hsatcx2
eval "$(conda shell.bash hook)"
conda activate /mathspace/data01/mathbio_lab/python_environments/rapids

nvidia-smi

# Free GPU memory after median_normalize.py
python -c "import gc, cupy; gc.collect(); cupy.get_default_memory_pool().free_all_blocks()"

# ReLU Normalization (Clipping Negative Values)
python ../../codes/relu.py \
    --input "../../../Analysis/normalized_control" \
    --output "../../../Analysis/var2/normalized_relu"

# Free GPU memory after libsize_normalize.py
python -c "import gc, cupy; gc.collect(); cupy.get_default_memory_pool().free_all_blocks()"

# Min-Max Normalization
python ../../codes/min_max.py \
    --input "../../../Analysis/var2/normalized_relu" \
    --output "../../../Analysis/var2/normalized_min_max"

# Free GPU memory after control_normalize.py
python -c "import gc, cupy; gc.collect(); cupy.get_default_memory_pool().free_all_blocks()"


python ../../codes/compute_correlation.py \
    --input "../../../Analysis/var2/normalized_min_max" \
    --output "./correlation_matrix.csv" \
    --method "spearman" \
    --chunk-size 30


echo "Pipeline completed successfully!"
