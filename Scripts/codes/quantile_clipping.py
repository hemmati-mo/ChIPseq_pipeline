import os
import cudf
import time
import argparse
import shutil

def clip_outliers(input_dir, output_dir=None, suffix=None, lower_quantile=0.0001, upper_quantile=0.9999):
    """
    Reads all Parquet files in the input directory using cuDF and clips outliers 
    (values below the specified lower quantile to the lower quantile value and 
    values above the upper quantile to the upper quantile value).

    Args:
        input_dir (str): Path to the directory containing Parquet files.
        output_dir (str, optional): Path to the output directory. If None, a temporary directory is used.
        suffix (str, optional): Suffix to add to output filenames. If None, files retain original names.
        lower_quantile (float, optional): Lower quantile threshold for clipping. Default is 0.0001.
        upper_quantile (float, optional): Upper quantile threshold for clipping. Default is 0.9999.

    Returns:
        None
    """

    # Ensure quantile values are valid
    if not (0 <= lower_quantile < upper_quantile <= 1):
        raise ValueError("Invalid quantile values! Ensure 0 <= lower_quantile < upper_quantile <= 1.")

    # If suffix is given but output_dir is not, raise an error
    if suffix and output_dir is None:
        raise ValueError("Error: --suffix is provided but --output is not defined. Please specify --output or remove --suffix.")

    # If no output directory is specified, use a hidden temporary folder next to input
    temp_output = False
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(input_dir), ".tmp_clipped")
        temp_output = True
    
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    print(f"Starting Outlier Clipping (Replacing extremes with quantile values)...", flush=True)
    print(f"Input Directory: {input_dir}", flush=True)
    print(f"Output Directory: {output_dir} (Temporary: {temp_output})", flush=True)
    print(f"Output Suffix: {suffix if suffix else '(None - Keeping original names)'}", flush=True)
    print(f"Lower Quantile: {lower_quantile}, Upper Quantile: {upper_quantile}", flush=True)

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

            # Process each numerical column
            for column_name in df.columns:
                column = df[column_name]

                # Compute quantiles based on user input
                lower_bound = column.quantile(lower_quantile)  
                upper_bound = column.quantile(upper_quantile)  

                # Clip values to stay within the calculated bounds
                clipped_column = column.clip(lower=lower_bound, upper=upper_bound)

                # Update the DataFrame
                df[column_name] = clipped_column

            # Construct output filename
            base_name = file_name.replace(".parquet", "")
            output_file = f"{base_name}{suffix}.parquet" if suffix else file_name
            output_path = os.path.join(output_dir, output_file)

            # Save the clipped DataFrame to a new Parquet file
            df.to_parquet(output_path)

            # End timing for the current file
            end_time = time.time()
            print(f"Processed and saved: {output_path} in {end_time - start_time:.2f} seconds", flush=True)

    # End timing the entire process
    total_end_time = time.time()
    print(f"Total processing time: {total_end_time - total_start_time:.2f} seconds", flush=True)

    # If using temporary directory, overwrite input and remove the temp directory
    if temp_output:
        print(f"Overwriting input directory with clipped files...", flush=True)

        # Remove original files
        for file_name in os.listdir(input_dir):
            file_path = os.path.join(input_dir, file_name)
            if file_name.endswith(".parquet"):
                os.remove(file_path)

        # Move clipped files to the original input directory
        for file_name in os.listdir(output_dir):
            shutil.move(os.path.join(output_dir, file_name), os.path.join(input_dir, file_name))

        # Remove the temporary directory
        os.rmdir(output_dir)
        print(f"Outlier clipping complete. Input directory updated, and temporary directory removed.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clip outliers (replace extreme values with quantile-based thresholds) in all Parquet files in a directory.")
    parser.add_argument("--input", required=True, help="Path to input directory containing Parquet files.")
    parser.add_argument("--output", default=None, help="Path to output directory. If not specified, overwrites input.")
    parser.add_argument("--suffix", default=None, help="Optional suffix for output filenames (e.g., '_clipped').")
    parser.add_argument("--lower", type=float, default=0.0001, help="Lower quantile for clipping (default: 0.0001).")
    parser.add_argument("--upper", type=float, default=0.9999, help="Upper quantile for clipping (default: 0.9999).")

    args = parser.parse_args()

    clip_outliers(
        input_dir=args.input,
        output_dir=args.output,
        suffix=args.suffix,
        lower_quantile=args.lower,
        upper_quantile=args.upper
    )
