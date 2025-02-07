import os
import cudf
import cupy as cp
import time
import argparse
import shutil
import pyarrow.parquet as pq  # Required for row group metadata

# Define Kernel Functions
def gaussian_kernel(x, x_i, bandwidth):
    return cp.exp(-0.5 * ((x - x_i) / bandwidth) ** 2) / (cp.sqrt(2 * cp.pi) * bandwidth)

def tophat_kernel(x, x_i, bandwidth):
    return cp.where(cp.abs(x - x_i) <= bandwidth, 0.5 / bandwidth, 0)

def epanechnikov_kernel(x, x_i, bandwidth):
    k = cp.maximum(1 - ((x - x_i) / bandwidth) ** 2, 0)
    return 0.75 * k / bandwidth

def exponential_kernel(x, x_i, bandwidth):
    return cp.exp(-cp.abs(x - x_i) / bandwidth) / (2 * bandwidth)

def linear_kernel(x, x_i, bandwidth):
    k = cp.maximum(1 - cp.abs(x - x_i) / bandwidth, 0)
    return k / bandwidth

def cosine_kernel(x, x_i, bandwidth):
    k = cp.where(cp.abs(x - x_i) <= bandwidth, (cp.pi / 4) * cp.cos((cp.pi / 2) * (x - x_i) / bandwidth), 0)
    return k / bandwidth

KERNEL_FUNCTIONS = {
    "gaussian": gaussian_kernel,
    "tophat": tophat_kernel,
    "epanechnikov": epanechnikov_kernel,
    "exponential": exponential_kernel,
    "linear": linear_kernel,
    "cosine": cosine_kernel
}

def kde_estimate(data, eval_points, bandwidth, kernel_func, batch_size=1_000_000):
    """Computes the KDE estimate at evaluation points in batches."""
    n = len(data)
    kde_values = cp.zeros_like(eval_points)
    num_batches = (n + batch_size - 1) // batch_size  # Ceiling division

    for i in range(num_batches):
        batch_start = i * batch_size
        batch_end = min((i + 1) * batch_size, n)
        batch_data = data[batch_start:batch_end]

        # Compute kernel values for the current batch
        kernel_values = kernel_func(eval_points[:, None], batch_data, bandwidth)
        kde_values += cp.sum(kernel_values, axis=1)

    return kde_values / n

def kde_cdf_transform(data, bandwidth, kernel_func, grid_size=2000, batch_size=1_000_000):
    """Computes the KDE-based CDF transformation for normalization using a fixed grid and batching."""
    data = cp.asarray(data)
    eval_points = cp.linspace(cp.min(data), cp.max(data), grid_size)  # Fixed grid
    pdf_values = kde_estimate(data, eval_points, bandwidth, kernel_func, batch_size)
    cdf_values = cp.cumsum(pdf_values) / cp.sum(pdf_values)  # Compute the CDF
    return cp.interp(data, eval_points, cdf_values)  # Map values to CDF

def kde_normalize(input_dir, output_dir=None, suffix=None, bandwidth=1.0, kernel="gaussian", grid_size=2000, batch_size=1_000_000):
    """
    Applies KDE-based normalization to Parquet files in the input directory **in chunks**.

    Args:
        input_dir (str): Path to directory containing Parquet files.
        output_dir (str, optional): Path to output directory. If None, a temporary directory is used.
        suffix (str, optional): Suffix to add to output filenames. If None, files retain original names.
        bandwidth (float): Bandwidth parameter for KDE.
        kernel (str): Kernel type (gaussian, tophat, epanechnikov, exponential, linear, cosine).
        grid_size (int): Number of points in the evaluation grid for KDE.
        batch_size (int): Number of rows processed per batch.
    """
    if kernel not in KERNEL_FUNCTIONS:
        raise ValueError(f"Error: Unsupported kernel '{kernel}'. Choose from {list(KERNEL_FUNCTIONS.keys())}.")

    kernel_func = KERNEL_FUNCTIONS[kernel]

    if suffix and output_dir is None:
        raise ValueError("Error: --suffix is provided but --output is not defined. Please specify --output or remove --suffix.")

    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(input_dir), ".tmp_kde")
        os.makedirs(output_dir, exist_ok=True)
        temp_output = True
    else:
        temp_output = False
        os.makedirs(output_dir, exist_ok=True)

    print(f"Starting KDE Normalization...")
    print(f"Input Directory: {input_dir}")
    print(f"Output Directory: {output_dir} (Temporary: {temp_output})")
    print(f"Output Suffix: {suffix if suffix else '(None - Keeping original names)'}")
    print(f"Bandwidth: {bandwidth}, Kernel: {kernel}")
    print(f"Grid Size: {grid_size}, Batch Size: {batch_size}")

    total_start_time = time.time()

    for file_name in os.listdir(input_dir):
        if file_name.endswith(".parquet"):
            file_path = os.path.join(input_dir, file_name)
            output_file = f"{file_name.replace('.parquet', '')}{suffix}.parquet" if suffix else file_name
            output_path = os.path.join(output_dir, output_file)

            # Get row group metadata
            parquet_file = pq.ParquetFile(file_path)
            num_row_groups = parquet_file.num_row_groups

            print(f"\nProcessing {file_name} with {num_row_groups} row groups...")

            processed_chunks = []

            for i in range(num_row_groups):
                start_time = time.time()

                # Read one row group at a time
                df = cudf.read_parquet(file_path, row_groups=[i])
                column_name = df.columns[0]
                column = df[column_name].to_cupy()

                # Apply KDE normalization
                normalized_column = kde_cdf_transform(column, bandwidth, kernel_func, grid_size, batch_size)

                # Convert back to cuDF
                normalized_df = cudf.DataFrame({column_name: cudf.Series(normalized_column)})
                processed_chunks.append(normalized_df)

                end_time = time.time()
                print(f"Processed row group {i+1}/{num_row_groups} in {end_time - start_time:.2f} sec")

            # Concatenate all processed chunks and save
            final_df = cudf.concat(processed_chunks)
            final_df.to_parquet(output_path)

            print(f"Saved normalized file: {output_path}")

    total_end_time = time.time()
    print(f"\nTotal processing time: {total_end_time - total_start_time:.2f} sec")

    if temp_output:
        print(f"Overwriting input directory with KDE-normalized files...")

        for file_name in os.listdir(input_dir):
            file_path = os.path.join(input_dir, file_name)
            if file_name.endswith(".parquet"):
                os.remove(file_path)

        for file_name in os.listdir(output_dir):
            shutil.move(os.path.join(output_dir, file_name), os.path.join(input_dir, file_name))

        os.rmdir(output_dir)
        print(f"Normalization complete. Input directory updated, and temporary directory removed.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Apply KDE-based normalization to all Parquet files in a directory.")
    parser.add_argument("--input", required=True, help="Path to input directory containing Parquet files.")
    parser.add_argument("--output", default=None, help="Path to output directory. If not specified, overwrites input.")
    parser.add_argument("--suffix", default=None, help="Optional suffix for output filenames (e.g., '_kde').")
    parser.add_argument("--bandwidth", type=float, default=1.0, help="Bandwidth for KDE.")
    parser.add_argument("--kernel", type=str, default="gaussian",
                        choices=["gaussian", "tophat", "epanechnikov", "exponential", "linear", "cosine"],
                        help="Kernel type for KDE.")
    parser.add_argument("--grid_size", type=int, default=2000, help="Number of points in the evaluation grid for KDE.")
    parser.add_argument("--batch_size", type=int, default=1_000_000, help="Number of rows processed per batch.")

    args = parser.parse_args()

    kde_normalize(
        input_dir=args.input,
        output_dir=args.output,
        suffix=args.suffix,
        bandwidth=args.bandwidth,
        kernel=args.kernel,
        grid_size=args.grid_size,
        batch_size=args.batch_size
    )