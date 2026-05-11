# ChIP-seq Signal Normalization Pipeline

GPU-accelerated normalization and correlation workflow for large ChIP-seq signal matrices, developed for *Plasmodium falciparum* datasets on an A100 GPU cluster node.

The pipeline starts from a wide CSV matrix where columns are samples and rows are genomic signal positions. It converts the matrix to Parquet, normalizes each sample signal, applies control subtraction, and produces a sample-by-sample correlation matrix.

## Repository layout

```text
Scripts/
  codes/                 Python utilities for conversion, normalization, and QC
  pipelines/pipeline.sh  Main SLURM pipeline
  pipelines/var*/        Archived pipeline variants and run logs
```

## Main workflow

`Scripts/pipelines/pipeline.sh` runs the following stages:

1. Convert the input CSV matrix to Parquet with `csv2parquet.py`.
2. Library-size normalize each sample with `libsize_normalize.py`.
3. Apply min-max normalization with `min_max.py`.
4. Apply z-score normalization with `zscore_normalize.py`.
5. Median-center each signal with `median_normalize.py`.
6. Clip negative values to zero with `relu.py`.
7. Subtract one or two assigned controls with `control_normalize.py`.
8. Apply KDE-based distribution normalization with `kde_normalize.py`.
9. Compute a Spearman or Pearson correlation matrix with `compute_correlation.py`.

Intermediate outputs are written as one Parquet file per sample so the large matrix can be processed in GPU-friendly chunks.

## Inputs

The pipeline expects:

- A CSV signal matrix, with sample IDs as column names and numeric signal values in each column.
- A labels CSV with at least these columns:
  - `sampleID`: sample name matching a matrix column
  - `lib_size`: library size used for scaling
  - `assigned_control1`: first control sample, or blank
  - `assigned_control2`: second control sample, or blank

Update the paths in `Scripts/pipelines/pipeline.sh` before submitting. The checked-in script currently uses example relative paths such as `../../../Data/test.csv` and `../../Analysis/...`.

## Environment

This code is intended for a SLURM cluster with an NVIDIA A100 GPU and a RAPIDS-compatible Python environment.

Required Python packages include:

- `cudf`
- `cupy`
- `pyarrow`
- `pandas`
- `numpy`

The provided SLURM script loads CUDA and activates an existing RAPIDS conda environment:

```bash
module load cuda-11.1.0-gcc-9.3.0-hsatcx2
conda activate /mathspace/data01/mathbio_lab/python_environments/rapids
```

Adjust these lines for your cluster.

## Running

From a pipeline directory:

```bash
mkdir -p logFiles
sbatch pipeline.sh
```

For the top-level main pipeline:

```bash
cd Scripts/pipelines
mkdir -p logFiles
sbatch pipeline.sh
```

The final output is a CSV correlation matrix, for example:

```text
Analysis/correlation_matrix.csv
```

## Useful standalone commands

Convert a large CSV to Parquet:

```bash
python Scripts/codes/csv2parquet.py \
  --input Data/signals.csv \
  --output Analysis/signals.parquet \
  --chunksize 1000000
```

Compute correlations from a directory of per-sample Parquet files:

```bash
python Scripts/codes/compute_correlation.py \
  --input Analysis/normalized_kde \
  --output Analysis/correlation_matrix.csv \
  --method spearman \
  --chunk-size 30
```

## Notes

- `Scripts/pipelines/var1` through `var5` contain earlier normalization experiments and their output logs.
- Normalization scripts accept `--input`, `--output`, and optional `--suffix` arguments.
- GPU memory is explicitly released between major stages in the SLURM scripts using `cupy.get_default_memory_pool().free_all_blocks()`.
- Tune chunk sizes for the number of samples, signal length, and available GPU memory.
