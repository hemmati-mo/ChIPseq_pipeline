#!/bin/bash

#SBATCH --job-name=csv2parquet
#SBATCH -n 24
#SBATCH --account=math
#SBATCH --time=01-10:00:00
#SBATCH --mem=80gb
#SBATCH --partition=Intel6248,Intel6326
#SBATCH --error="logFiles/%x_%A.err"
#SBATCH --output="logFiles/%x_%A.out"
##SBATCH --array=0-99c

eval "$(conda shell.bash hook)"
conda activate chemprop_cpu

# Convert CSV to Parquet
python ../../codes/csv2parquet.py \
    -i "/mathspace/data01/nachiket.shankar001/tmp_2024-11-13/combined_2024-11-05/cols_as_samples/combined_matrices_2024-12-23.csv" \
    -o "../../../Analysis/combined_matrices_2024-12-23.parquet" \
    -c 2000000