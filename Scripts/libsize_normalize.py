import cudf
import pandas as pd
import pyarrow.parquet as pq
import os
import time

# File paths
parquet_file = "../data/combined_matrices_2024-12-23.parquet"
labels_file = "../data/data_labels_with_controls.csv"
output_directory = "../analysis/columns_libsize_normalized"

# Ensure the output directory exists
os.makedirs(output_directory, exist_ok=True)

# Step 1: Read the labels file to get library sizes
start_time = time.time()
print("Reading the labels file...", flush=True)
labels_df = pd.read_csv(labels_file, header=None, names=["column_name", "lib_size", "col3", "col4"])

# Convert the lib_size column to numeric
labels_df["lib_size"] = pd.to_numeric(labels_df["lib_size"], errors="coerce")

# Extract the required columns
lib_sizes = labels_df[["column_name", "lib_size"]]
print(f"Labels file read in {time.time() - start_time:.2f} seconds.", flush=True)

# Step 2: Read Parquet metadata to get column names
start_time = time.time()
print("Reading Parquet metadata to get column names...", flush=True)
parquet_metadata = pq.read_schema(parquet_file)  # Read schema only
parquet_columns = parquet_metadata.names  # Get column names
print(f"Columns detected: {len(parquet_columns)}", flush=True)
print(f"Parquet metadata read in {time.time() - start_time:.2f} seconds.", flush=True)

# Verify if all Parquet columns are mentioned in the labels file
missing_columns = [col for col in parquet_columns if col not in lib_sizes["column_name"].to_list()]
if missing_columns:
    print(f"Error: The following columns are missing in the labels file:\n{missing_columns}", flush=True)
    raise ValueError("Mismatch between Parquet columns and labels file.")
else:
    print("All columns are accounted for in the labels file.", flush=True)

# Step 3: Normalize columns in chunks of 50 and save each column separately
chunk_size = 50
print(f"Processing columns in chunks of {chunk_size}...", flush=True)

overall_start_time = time.time()  # Overall processing timer

for chunk_start in range(0, len(parquet_columns), chunk_size):
    chunk_end = min(chunk_start + chunk_size, len(parquet_columns))
    chunk_columns = parquet_columns[chunk_start:chunk_end]
    
    chunk_start_time = time.time()
    print(f"Processing chunk: columns {chunk_start} to {chunk_end - 1}...", flush=True)
    
    # Read the chunk of columns from the Parquet file
    chunk_data = cudf.read_parquet(parquet_file, columns=chunk_columns)
    print(f"Chunk read in {time.time() - chunk_start_time:.2f} seconds.", flush=True)
    
    # Normalize each column and save it individually
    for col in chunk_columns:
        col_start_time = time.time()
        lib_size = lib_sizes.loc[lib_sizes["column_name"] == col, "lib_size"].values[0]
        
        if pd.isna(lib_size) or lib_size == 0:
            print(f"Skipping column {col} due to invalid library size.", flush=True)
            continue
             
        # Normalize the column (ensure lib_size is a float)
        chunk_data[col] = chunk_data[col] / float(lib_size)
        
        # Save the normalized column
        output_file = os.path.join(output_directory, f"{col}_libsize_normalized.parquet")
        chunk_data[[col]].to_parquet(output_file)

    print(f"Chunk {chunk_start} to {chunk_end - 1} processed in {time.time() - chunk_start_time:.2f} seconds.", flush=True)

print(f"Normalization completed for all columns in {time.time() - overall_start_time:.2f} seconds.", flush=True)
