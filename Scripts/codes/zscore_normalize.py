import os
import cudf
import time
import argparse
import shutil

def zscore_normalize(input_dir, output_dir=None, suffix=None):
    """
    Applies Z-score normalization to all Parquet files in the input directory.

    Args:
        input_dir (str): Path to the directory containing Parquet files.
        output_dir (str, optional): Path to the output directory. If None, a temporary directory is used.
        suffix (str, optional): Suffix to add to output filenames. If None, files retain original names.

    Returns:
        None
    """

    # If suffix is given but output_dir is not, raise an error
    if suffix and output_dir is None:
        raise ValueError("Error: --suffix is provided but --output is not defined. Please specify --output or remove --suffix.")

    # If no output directory is specified, use a hidden temporary folder next to input
    temp_output = False
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(input_dir), ".tmp_zscore")
        temp_output = True
    
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    print(f"Starting Z-Score Normalization...", flush=True)
    print(f"Input Directory: {input_dir}", flush=True)
    print(f"Output Directory: {output_dir} (Temporary: {temp_output})", flush=True)
    print(f"Output Suffix: {suffix if suffix else '(None - Keeping original names)'}", flush=True)

    # Start timing the entire process
    total_start_time = time.time()

    # Process all Parquet files in the input directory
    for file_name in os.listdir(input_dir):
        if file_name.endswith(".parquet"):
            file_path = os.path.join(input_dir, file_name)

            # Start timing for the current file
            start_time = time.time()

            # Read the Parquet file into a cuDF DataFrame
            df = cudf.read_parquet(file_path)

            # Assuming the file contains a single column
            column_name = df.columns[0]
            column = df[column_name]

            # Compute mean (μ) and standard deviation (σ)
            col_mean = column.mean()
            col_std = column.std()

            # Perform Z-score normalization
            normalized_column = (column - col_mean) / col_std

            # Create a new DataFrame with the normalized column
            normalized_df = cudf.DataFrame({column_name: normalized_column})

            # Construct output filename
            base_name = file_name.replace(".parquet", "")
            output_file = f"{base_name}{suffix}.parquet" if suffix else file_name
            output_path = os.path.join(output_dir, output_file)

            # Save the normalized column to a new Parquet file
            normalized_df.to_parquet(output_path)

            # End timing for the current file
            end_time = time.time()
            print(f"Processed and saved: {output_path} in {end_time - start_time:.2f} seconds", flush=True)

    # End timing the entire process
    total_end_time = time.time()
    print(f"Total processing time: {total_end_time - total_start_time:.2f} seconds", flush=True)

    # If using temporary directory, overwrite input and remove the temp directory
    if temp_output:
        print(f"Overwriting input directory with normalized files...", flush=True)

        # Remove original files
        for file_name in os.listdir(input_dir):
            file_path = os.path.join(input_dir, file_name)
            if file_name.endswith(".parquet"):
                os.remove(file_path)

        # Move normalized files to the original input directory
        for file_name in os.listdir(output_dir):
            shutil.move(os.path.join(output_dir, file_name), os.path.join(input_dir, file_name))

        # Remove the temporary directory
        os.rmdir(output_dir)
        print(f"Normalization complete. Input directory updated, and temporary directory removed.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Apply Z-Score normalization to all Parquet files in a directory.")
    parser.add_argument("--input", required=True, help="Path to input directory containing Parquet files.")
    parser.add_argument("--output", default=None, help="Path to output directory. If not specified, overwrites input.")
    parser.add_argument("--suffix", default=None, help="Optional suffix for output filenames (e.g., '_zscore').")

    args = parser.parse_args()

    zscore_normalize(
        input_dir=args.input,
        output_dir=args.output,
        suffix=args.suffix
    )
