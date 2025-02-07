import os
import cudf
import time

def min_max_normalize(input_dir, output_dir):
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Start timing the entire process
    total_start_time = time.time()

    # Loop through all parquet files in the input directory
    for file_name in os.listdir(input_dir):
        if file_name.endswith("_control_normalized.parquet"):
            file_path = os.path.join(input_dir, file_name)

            # Start timing for the current file
            start_time = time.time()

            # Read the parquet file into a cudf DataFrame
            df = cudf.read_parquet(file_path)

            # Assuming the file contains a single column
            column_name = df.columns[0]
            column = df[column_name]

            # Compute min and max
            col_min = column.min()
            col_max = column.max()

            # Perform min-max normalization
            normalized_column = (column - col_min) / (col_max - col_min)

            # Create a new DataFrame with the normalized column
            normalized_df = cudf.DataFrame({column_name: normalized_column})

            # Save the normalized column to a new parquet file
            base_name = file_name.replace("_control_normalized.parquet", "")
            output_file = f"{base_name}_min_max_normalized.parquet"
            output_path = os.path.join(output_dir, output_file)
            normalized_df.to_parquet(output_path)

            # End timing for the current file
            end_time = time.time()
            print(f"Processed and saved: {output_path} in {end_time - start_time:.2f} seconds")

    # End timing the entire process
    total_end_time = time.time()
    print(f"Total processing time: {total_end_time - total_start_time:.2f} seconds")

# Define input and output directories
input_directory = "../analysis/columns_controls_normalized/"
output_directory = "../analysis/columns_min_max_normalized/"

# Run the normalization function
min_max_normalize(input_directory, output_directory)
