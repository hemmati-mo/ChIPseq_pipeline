import os
import cudf
import pandas as pd
import time
import argparse
import shutil

def control_normalize(input_dir, labels_file, output_dir, column_name, control_1_column, control_2_column, suffix=None):
    """
    Applies Control-Based Normalization to all Parquet files in the input directory.
    Subtracts the control values from the corresponding experimental column.

    Args:
        input_dir (str): Path to the directory containing input Parquet files.
        labels_file (str): Path to the labels CSV file containing control mappings.
        output_dir (str): Path to the output directory.
        column_name (str): Name of the experimental sample column.
        control_1_column (str): Name of the first control column.
        control_2_column (str): Name of the second control column.
        suffix (str, optional): Suffix to add to output filenames. If None, files retain original names.

    Returns:
        None
    """

    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    print(f"Starting Control-Based Normalization...", flush=True)
    print(f"Input Directory: {input_dir}", flush=True)
    print(f"Labels File: {labels_file}", flush=True)
    print(f"Output Directory: {output_dir}", flush=True)
    print(f"Column Name: {column_name}, Control 1: {control_1_column}, Control 2: {control_2_column}", flush=True)
    print(f"Output Suffix: {suffix if suffix else '(None - Keeping original names)'}", flush=True)

    # Step 1: Read the labels file
    start_time = time.time()
    labels_df = pd.read_csv(labels_file)
    print(f"Labels file read in {time.time() - start_time:.2f} seconds.", flush=True)

    # Step 2: Process each row in the labels file
    overall_start_time = time.time()

    for idx, row in labels_df.iterrows():
        row_start_time = time.time()
        main_col = row[column_name]
        control_1 = row[control_1_column]
        control_2 = row[control_2_column]

        print(f"Processing column: {main_col}", flush=True)

        # Load the main column
        main_col_file = os.path.join(input_dir, f"{main_col}.parquet")
        if not os.path.exists(main_col_file):
            print(f"Warning: File not found for {main_col}. Skipping...", flush=True)
            continue
        main_data = cudf.read_parquet(main_col_file)

        # Initialize control subtraction
        control_data = None

        # If both controls are missing, save the main column as is
        if pd.isna(control_1) and pd.isna(control_2):
            print(f"No controls for {main_col}. Saving as is.", flush=True)
            output_file = os.path.join(output_dir, f"{main_col}{suffix}.parquet" if suffix else f"{main_col}.parquet")
            main_data.to_parquet(output_file)
            print(f"Column {main_col} saved as is in {time.time() - row_start_time:.2f} seconds.", flush=True)
            continue

        # If only the first control exists
        if not pd.isna(control_1) and pd.isna(control_2):
            control_file = os.path.join(input_dir, f"{control_1}.parquet")
            if not os.path.exists(control_file):
                print(f"Warning: Control file {control_1} not found for {main_col}. Skipping...", flush=True)
                continue
            control_data = cudf.read_parquet(control_file)
            main_data[main_col] -= control_data[control_1]
            print(f"Subtracted {control_1} from {main_col}.", flush=True)

        # If only the second control exists
        if pd.isna(control_1) and not pd.isna(control_2):
            control_file = os.path.join(input_dir, f"{control_2}.parquet")
            if not os.path.exists(control_file):
                print(f"Warning: Control file {control_2} not found for {main_col}. Skipping...", flush=True)
                continue
            control_data = cudf.read_parquet(control_file)
            main_data[main_col] -= control_data[control_2]
            print(f"Subtracted {control_2} from {main_col}.", flush=True)

        # If two controls exist, average them and subtract
        if not pd.isna(control_1) and not pd.isna(control_2):
            control_file_1 = os.path.join(input_dir, f"{control_1}.parquet")
            control_file_2 = os.path.join(input_dir, f"{control_2}.parquet")

            # Check if both control files exist
            if not os.path.exists(control_file_1) or not os.path.exists(control_file_2):
                print(
                    f"Warning: One or both control files ({control_1}, {control_2}) not found for {main_col}. Skipping...",
                    flush=True,
                )
                continue

            control_data_1 = cudf.read_parquet(control_file_1)
            control_data_2 = cudf.read_parquet(control_file_2)
            control_data = (control_data_1[control_1] + control_data_2[control_2]) / 2
            main_data[main_col] -= control_data
            print(f"Subtracted average of {control_1} and {control_2} from {main_col}.", flush=True)

        # Save the control-normalized column
        output_file = os.path.join(output_dir, f"{main_col}{suffix}.parquet" if suffix else f"{main_col}.parquet")
        main_data.to_parquet(output_file)
        print(f"Control-normalized file saved for {main_col} at {output_file} in {time.time() - row_start_time:.2f} seconds.", flush=True)

    print(f"Control normalization completed for all columns in {time.time() - overall_start_time:.2f} seconds.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Apply Control-Based Normalization to all Parquet files in a directory.")
    parser.add_argument("--input", required=True, help="Path to input directory containing Parquet files.")
    parser.add_argument("--labels", required=True, help="Path to labels CSV file.")
    parser.add_argument("--output", required=True, help="Path to output directory.")
    parser.add_argument("--column-name", required=True, help="Column name for experimental samples.")
    parser.add_argument("--control-1-column", required=True, help="Column name for first control.")
    parser.add_argument("--control-2-column", required=True, help="Column name for second control.")
    parser.add_argument("--suffix", default=None, help="Optional suffix for output filenames (e.g., '_control').")

    args = parser.parse_args()

    control_normalize(
        input_dir=args.input,
        labels_file=args.labels,
        output_dir=args.output,
        column_name=args.column_name,
        control_1_column=args.control_1_column,
        control_2_column=args.control_2_column,
        suffix=args.suffix
    )
