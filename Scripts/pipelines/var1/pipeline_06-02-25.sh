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



# # Free GPU memory after CSV to Parquet
# python -c "import gc, cupy; gc.collect(); cupy.get_default_memory_pool().free_all_blocks()"

# # Library Size Normalization
# python ../../codes/libsize_normalize.py \
#     --input "../../../Analysis/combined_matrices_2024-12-23.parquet" \
#     --labels "../../../Data/data_labels_with_controls.csv" \
#     --output "../../../Analysis/normalized_libsize" \
#     --column-name "sampleID" \
#     --lib-size-column "lib_size" \
#     --chunk-size 100

# # Free GPU memory after libsize_normalize.py
# python -c "import gc, cupy; gc.collect(); cupy.get_default_memory_pool().free_all_blocks()"


# # Control-Based Normalization
# python ../../codes/control_normalize.py \
#     --input "../../../Analysis/normalized_libsize" \
#     --labels "../../../Data/data_labels_with_controls.csv" \
#     --output "../../../Analysis/normalized_control" \
#     --column-name "sampleID" \
#     --control-1-column "assigned_control1" \
#     --control-2-column "assigned_control2"

# # Free GPU memory after control_normalize.py
# python -c "import gc, cupy; gc.collect(); cupy.get_default_memory_pool().free_all_blocks()"

# Min-Max Normalization
python ../../codes/min_max.py \
    --input "../../../Analysis/normalized_control" \
    --output "../../../Analysis/var1/normalized_minmax"

# Free GPU memory after min_max.py
python -c "import gc, cupy; gc.collect(); cupy.get_default_memory_pool().free_all_blocks()"


python ../../codes/compute_correlation.py \
    --input "../../../Analysis/var1/normalized_minmax" \
    --output "./correlation_matrix.csv" \
    --method "spearman" \
    --chunk-size 30


echo "Pipeline completed successfully!"
