import os
import cudf
import time

def clip_negatives(input_dir, output_dir):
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
            df[column_name] = df[column_name].clip(lower=0)  # Clip negative values to zero

            # Save the modified column to a new parquet file
            base_name = file_name.replace("_control_normalized.parquet", "")
            output_file = f"{base_name}_clipped_negatives.parquet"
            output_path = os.path.join(output_dir, output_file)
            df.to_parquet(output_path)

            # End timing for the current file
            end_time = time.time()
            print(f"Processed and saved: {output_path} in {end_time - start_time:.2f} seconds")

    # End timing the entire process
    total_end_time = time.time()
    print(f"Total processing time: {total_end_time - total_start_time:.2f} seconds")

# Define input and output directories
input_directory = "../analysis/columns_controls_normalized/"
output_directory = "../analysis/columns_clipped_negatives/"

# Run the function
clip_negatives(input_directory, output_directory)
