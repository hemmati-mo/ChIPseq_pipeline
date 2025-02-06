import os
import cudf
import pandas as pd
import time

# File paths
labels_file = "../data/data_labels_with_controls.csv"
input_directory = "../analysis/columns_libsize_normalized"
output_directory = "../analysis/columns_controls_normalized"

# Ensure the output directory exists
os.makedirs(output_directory, exist_ok=True)

# Step 1: Read the labels file
start_time = time.time()
print("Reading the labels file...", flush=True)
labels_df = pd.read_csv(
    labels_file, header=None, names=["column_name", "lib_size", "control_1", "control_2"]
)
print(f"Labels file read in {time.time() - start_time:.2f} seconds.", flush=True)

# Step 2: Process each row in the labels file
overall_start_time = time.time()

for idx, row in labels_df.iterrows():
    row_start_time = time.time()
    main_col = row["column_name"]
    control_1 = row["control_1"]
    control_2 = row["control_2"]

    print(f"Processing column: {main_col}", flush=True)
    
    # Load the main column
    main_col_file = os.path.join(input_directory, f"{main_col}_libsize_normalized.parquet")
    if not os.path.exists(main_col_file):
        print(f"Warning: File not found for {main_col}. Skipping...", flush=True)
        continue
    main_data = cudf.read_parquet(main_col_file)
    
    # Initialize control subtraction
    control_data = None
    
    # If both controls are missing, save the main column as is
    if pd.isna(control_1) and pd.isna(control_2):
        print(f"No controls for {main_col}. Saving as is.", flush=True)
        output_file = os.path.join(output_directory, f"{main_col}_control_normalized.parquet")
        main_data.to_parquet(output_file)
        print(f"Column {main_col} saved as is in {time.time() - row_start_time:.2f} seconds.", flush=True)
        continue

    # If only the first control exists
    if not pd.isna(control_1) and pd.isna(control_2):
        control_file = os.path.join(input_directory, f"{control_1}_libsize_normalized.parquet")
        if not os.path.exists(control_file):
            print(f"Warning: Control file {control_1} not found for {main_col}. Skipping...", flush=True)
            continue
        control_data = cudf.read_parquet(control_file)
        main_data[main_col] -= control_data[control_1]
        print(f"Subtracted {control_1} from {main_col}.", flush=True)

    # If only the second control exists
    if pd.isna(control_1) and not pd.isna(control_2):
        control_file = os.path.join(input_directory, f"{control_2}_libsize_normalized.parquet")
        if not os.path.exists(control_file):
            print(f"Warning: Control file {control_2} not found for {main_col}. Skipping...", flush=True)
            continue
        control_data = cudf.read_parquet(control_file)
        main_data[main_col] -= control_data[control_2]
        print(f"Subtracted {control_2} from {main_col}.", flush=True)

    # If two controls exist, average them and subtract
    if not pd.isna(control_1) and not pd.isna(control_2):
        control_file_1 = os.path.join(input_directory, f"{control_1}_libsize_normalized.parquet")
        control_file_2 = os.path.join(input_directory, f"{control_2}_libsize_normalized.parquet")
        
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
    output_file = os.path.join(output_directory, f"{main_col}_control_normalized.parquet")
    main_data.to_parquet(output_file)
    print(f"Control-normalized file saved for {main_col} at {output_file} in {time.time() - row_start_time:.2f} seconds.", flush=True)

print(f"Control normalization completed for all columns in {time.time() - overall_start_time:.2f} seconds.", flush=True)
