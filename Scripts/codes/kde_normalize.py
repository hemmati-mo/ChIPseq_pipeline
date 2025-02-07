import os
import cudf
import cupy as cp
import time
import argparse
import shutil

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

def kde_estimate(data, eval_points, bandwidth, kernel):
    """
    Computes the KDE estimate at evaluation points.
    """
    n = len(data)
    kernel_func = KERNEL_FUNCTIONS[kernel]
    kernel_values = cp.sum(kernel_func(eval_points[:, None], data, bandwidth), axis=1)
    return kernel_values / n

def kde_cdf_transform(data, bandwidth, kernel):
    """
    Computes the KDE-based CDF transformation for normalization.
    """
    data = cp.asarray(data)
    eval_points = cp.sort(data)  # Sort the data to compute CDF
    pdf_values = kde_estimate(data, eval_points, bandwidth, kernel)
    cdf_values = cp.cumsum(pdf_values) / cp.sum(pdf_values)  # Compute the CDF
    return cp.interp(data, eval_points, cdf_values)  # Map values to CDF

def kde_normalize(input_dir, output_dir=None, suffix=None, bandwidth=1.0, kernel="gaussian"):
    """
    Applies KDE-based normalization to all Parquet files in the input directory.

    Args:
        input_dir (str): Path to the directory containing Parquet files.
        output_dir (str, optional): Path to the output directory. If None, a temporary directory is used.
        suffix (str, optional): Suffix to add to output filenames. If None, files retain original names.
        bandwidth (float): Bandwidth parameter for KDE.
        kernel (str): Kernel type (gaussian, tophat, epanechnikov, exponential, linear, cosine).

    Returns:
        None
    """
    if kernel not in KERNEL_FUNCTIONS:
        raise ValueError(f"Error: Unsupported kernel '{kernel}'. Choose from {list(KERNEL_FUNCTIONS.keys())}.")

    if suffix and output_dir is None:
        raise ValueError("Error: --suffix is provided but --output is not defined. Please specify --output or remove --suffix.")

    temp_output = False
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(input_dir), ".tmp_kde")
        temp_output = True

    os.makedirs(output_dir, exist_ok=True)

    print(f"Starting KDE Normalization...", flush=True)
    print(f"Input Directory: {input_dir}", flush=True)
    print(f"Output Directory: {output_dir} (Temporary: {temp_output})", flush=True)
    print(f"Output Suffix: {suffix if suffix else '(None - Keeping original names)'}", flush=True)
    print(f"Bandwidth: {bandwidth}, Kernel: {kernel}", flush=True)

    total_start_time = time.time()

    for file_name in os.listdir(input_dir):
        if file_name.endswith(".parquet"):
            file_path = os.path.join(input_dir, file_name)

            start_time = time.time()
            df = cudf.read_parquet(file_path)

            column_name = df.columns[0]
            column = df[column_name].to_cupy()

            normalized_column = kde_cdf_transform(column, bandwidth, kernel)

            normalized_df = cudf.DataFrame({column_name: cudf.Series(normalized_column)})

            base_name = file_name.replace(".parquet", "")
            output_file = f"{base_name}{suffix}.parquet" if suffix else file_name
            output_path = os.path.join(output_dir, output_file)

            normalized_df.to_parquet(output_path)

            end_time = time.time()
            print(f"Processed and saved: {output_path} in {end_time - start_time:.2f} seconds", flush=True)

    total_end_time = time.time()
    print(f"Total processing time: {total_end_time - total_start_time:.2f} seconds", flush=True)

    if temp_output:
        print(f"Overwriting input directory with KDE-normalized files...", flush=True)

        for file_name in os.listdir(input_dir):
            file_path = os.path.join(input_dir, file_name)
            if file_name.endswith(".parquet"):
                os.remove(file_path)

        for file_name in os.listdir(output_dir):
            shutil.move(os.path.join(output_dir, file_name), os.path.join(input_dir, file_name))

        os.rmdir(output_dir)
        print(f"Normalization complete. Input directory updated, and temporary directory removed.", flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Apply KDE-based normalization to all Parquet files in a directory.")
    parser.add_argument("--input", required=True, help="Path to input directory containing Parquet files.")
    parser.add_argument("--output", default=None, help="Path to output directory. If not specified, overwrites input.")
    parser.add_argument("--suffix", default=None, help="Optional suffix for output filenames (e.g., '_kde').")
    parser.add_argument("--bandwidth", type=float, default=1.0, help="Bandwidth for KDE.")
    parser.add_argument("--kernel", type=str, default="gaussian",
                        choices=["gaussian", "tophat", "epanechnikov", "exponential", "linear", "cosine"],
                        help="Kernel type for KDE.")

    args = parser.parse_args()

    kde_normalize(
        input_dir=args.input,
        output_dir=args.output,
        suffix=args.suffix,
        bandwidth=args.bandwidth,
        kernel=args.kernel
    )
