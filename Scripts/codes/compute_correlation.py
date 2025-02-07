import os
import time
import cudf
import numpy as np
import pandas as pd
import argparse

def compute_correlation(input_dir, output_file, method="spearman", chunk_size=30):
    """
    Computes the correlation matrix of all Parquet files in the input directory.

    Args:
        input_dir (str): Directory containing Parquet files.
        output_file (str): Path to save the correlation matrix as a CSV file.
        method (str): Correlation method ("spearman" or "pearson").
        chunk_size (int): Number of files to process in each chunk.

    Returns:
        None
    """

    if method not in ["spearman", "pearson"]:
        raise ValueError("Error: Correlation method must be 'spearman' or 'pearson'.")

    # Get list of Parquet files
    parquet_files = sorted([f for f in os.listdir(input_dir) if f.endswith(".parquet")])
    num_files = len(parquet_files)
    print(f"Found {num_files} Parquet files in {input_dir}", flush=True)

    if num_files == 0:
        raise ValueError("Error: No Parquet files found in the directory.")

    num_chunks = (num_files + chunk_size - 1) // chunk_size

    # Initialize the full correlation matrix
    correlation_matrix = np.zeros((num_files, num_files))

    print(f"Computing {method} correlation matrix in chunks...", flush=True)
    start_time = time.time()

    for i in range(num_chunks):
        start_i = i * chunk_size
        end_i = min((i + 1) * chunk_size, num_files)
        chunk_i_files = parquet_files[start_i:end_i]
        chunk_i = cudf.concat(
            [cudf.read_parquet(os.path.join(input_dir, f)) for f in chunk_i_files], axis=1
        )

        for j in range(i, num_chunks):
            start_j = j * chunk_size
            end_j = min((j + 1) * chunk_size, num_files)
            chunk_j_files = parquet_files[start_j:end_j]

            if i == j:
                # Compute correlation within the same chunk
                corr_chunk = chunk_i.corr(method=method).to_numpy()
                correlation_matrix[start_i:end_i, start_i:end_i] = corr_chunk
            else:
                # Compute correlation between different chunks
                chunk_j = cudf.concat(
                    [cudf.read_parquet(os.path.join(input_dir, f)) for f in chunk_j_files], axis=1
                )
                combined_chunk = cudf.concat([chunk_i, chunk_j], axis=1)
                corr_chunk = combined_chunk.corr(method=method).to_numpy()

                # Extract relevant parts of the correlation matrix
                corr_ij = corr_chunk[:end_i - start_i, end_i - start_i:]
                corr_ji = corr_chunk[end_i - start_i:, :end_i - start_i]

                # Fill the full correlation matrix
                correlation_matrix[start_i:end_i, start_j:end_j] = corr_ij
                correlation_matrix[start_j:end_j, start_i:end_i] = corr_ji

            print(f"Processed chunks {i + 1}/{num_chunks} and {j + 1}/{num_chunks}", flush=True)

    print(f"Total time for computing correlation matrix: {time.time() - start_time:.2f} seconds", flush=True)

    # Clean up column names (remove file extensions)
    column_names = [f.replace(".parquet", "") for f in parquet_files]

    # Convert to Pandas DataFrame
    correlation_df = pd.DataFrame(correlation_matrix, columns=column_names, index=column_names)

    # Save to CSV
    correlation_df.to_csv(output_file)
    print(f"Correlation matrix saved to {output_file}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute correlation matrix of Parquet files.")
    parser.add_argument("--input", required=True, help="Path to directory containing Parquet files.")
    parser.add_argument("--output", required=True, help="Path to output CSV file for correlation matrix.")
    parser.add_argument("--method", type=str, default="spearman", choices=["spearman", "pearson"],
                        help="Correlation method: 'spearman' or 'pearson'.")
    parser.add_argument("--chunk-size", type=int, default=30, help="Chunk size for processing.")

    args = parser.parse_args()

    compute_correlation(
        input_dir=args.input,
        output_file=args.output,
        method=args.method,
        chunk_size=args.chunk_size
    )
