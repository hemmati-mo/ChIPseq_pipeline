#!/bin/bash

#SBATCH --job-name=test
#SBATCH -n 24
#SBATCH --account=math
#SBATCH --time=01-10:00:00
#SBATCH --mem=80gb
#SBATCH --partition=Intel6248,Intel6326
#SBATCH --error="logFiles/test.err"
#SBATCH --output="logFiles/test.out"
##SBATCH --array=0-99c

eval "$(conda shell.bash hook)"
conda activate chemprop_cpu

echo "test"

# Run the Python script
#python -u 03_normalize.py