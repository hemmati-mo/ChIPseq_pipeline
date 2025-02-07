#!/bin/bash

#SBATCH --job-name=pipeline_v1
#SBATCH -n 8
#SBATCH --time=23:00:00
#SBATCH --mem=40gb
#SBATCH --gres=gpu:1
#SBATCH --error=logFiles/test.err
#SBATCH --output=logFiles/test.out
#SBATCH --partition=DGXA100
#SBATCH --export=NONE

# Load CUDA and activate the environment
source /etc/profile
module load cuda-11.1.0-gcc-9.3.0-hsatcx2
eval "$(conda shell.bash hook)"
conda activate /mathspace/data01/mathbio_lab/python_environments/rapids

nvidia-smi

# Step 1: Convert CSV to Parquet
python ../codes/csv2parquet.py \
    -i "../../Data/test.csv" \
    -o "../../Analysis/test.parquet" \
    -c 1000000

# Free GPU memory after CSV to Parquet
python -c "import gc, cupy; gc.collect(); cupy.get_default_memory_pool().free_all_blocks()"

# Step 2: Library Size Normalization
python ../codes/libsize_normalize.py \
    --input "../../Analysis/test.parquet" \
    --labels "../../Data/data_labels_with_controls.csv" \
    --output "../../Analysis/normalized_libsize" \
    --column-name "sampleID" \
    --lib-size-column "lib_size" \
    --chunk-size 100

# Free GPU memory after libsize_normalize.py
python -c "import gc, cupy; gc.collect(); cupy.get_default_memory_pool().free_all_blocks()"

# Step 3: Min-Max Normalization
python ../codes/min_max.py \
    --input "../../Analysis/normalized_libsize" \
    --output "../../Analysis/normalized_minmax"

# Free GPU memory after min_max.py
python -c "import gc, cupy; gc.collect(); cupy.get_default_memory_pool().free_all_blocks()"

# Step 4: Z-Score Normalization
python ../codes/zscore_normalize.py \
    --input "../../Analysis/normalized_minmax" \
    --output "../../Analysis/normalized_zscore"

# Free GPU memory after zscore_normalize.py
python -c "import gc, cupy; gc.collect(); cupy.get_default_memory_pool().free_all_blocks()"

# Step 5: Median Normalization
python ../codes/median_normalize.py \
    --input "../../Analysis/normalized_zscore" \
    --output "../../Analysis/normalized_median"

# Free GPU memory after median_normalize.py
python -c "import gc, cupy; gc.collect(); cupy.get_default_memory_pool().free_all_blocks()"

# Step 6: ReLU Normalization (Clipping Negative Values)
python ../codes/relu.py \
    --input "../../Analysis/normalized_median" \
    --output "../../Analysis/normalized_relu"

# Free GPU memory after relu.py
python -c "import gc, cupy; gc.collect(); cupy.get_default_memory_pool().free_all_blocks()"

# Step 7: Control-Based Normalization
python ../codes/control_normalize.py \
    --input "../../Analysis/normalized_relu" \
    --labels "../../Data/data_labels_with_controls.csv" \
    --output "../../Analysis/normalized_control" \
    --column-name "sampleID" \
    --control-1-column "assigned_control1" \
    --control-2-column "assigned_control2"

# Free GPU memory after control_normalize.py
python -c "import gc, cupy; gc.collect(); cupy.get_default_memory_pool().free_all_blocks()"

python ../codes/kde_normalize.py \
    --input "../../Analysis/normalized_control" \
    --output "../../Analysis/normalized_kde" \
    --suffix "_kde" \
    --bandwidth 0.5 \
    --kernel epanechnikov

# Free GPU memory after control_normalize.py
python -c "import gc, cupy; gc.collect(); cupy.get_default_memory_pool().free_all_blocks()"

python ../codes/compute_correlation.py \
    --input "../../Analysis/normalized_kde" \
    --output "../../Analysis/correlation_matrix.csv" \
    --method "spearman" \
    --chunk-size 30


echo "Pipeline completed successfully!"
