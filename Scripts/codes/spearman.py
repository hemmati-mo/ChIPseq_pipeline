import os
import time
import cudf
import numpy as np
import pandas as pd

# Directory containing the Parquet files
parquet_dir = "../analysis/columns_min_max_normalized/"

# Get the list of Parquet files
parquet_files = sorted([f for f in os.listdir(parquet_dir) if f.endswith(".parquet")])
num_files = len(parquet_files)
print(f"Found {num_files} Parquet files.")

# Define chunk size
chunk_size = 30
num_chunks = (num_files + chunk_size - 1) // chunk_size

# Initialize the full correlation matrix
correlation_matrix = np.zeros((num_files, num_files))

# Compute correlation matrix in chunks
print("Computing correlation matrix in chunks...")
start_time = time.time()

for i in range(num_chunks):
    # Load chunk i
    start_i = i * chunk_size
    end_i = min((i + 1) * chunk_size, num_files)
    chunk_i_files = parquet_files[start_i:end_i]
    chunk_i = cudf.concat(
        [cudf.read_parquet(os.path.join(parquet_dir, f)) for f in chunk_i_files],
        axis=1
    )
    
    for j in range(i, num_chunks):
        # Load chunk j
        start_j = j * chunk_size
        end_j = min((j + 1) * chunk_size, num_files)
        chunk_j_files = parquet_files[start_j:end_j]
        
        if i == j:
            # Handle the case when i == j (same chunk)
            corr_chunk = chunk_i.corr(method="spearman").to_numpy()
            correlation_matrix[start_i:end_i, start_i:end_i] = corr_chunk
        else:
            # Handle the case when i != j (different chunks)
            chunk_j = cudf.concat(
                [cudf.read_parquet(os.path.join(parquet_dir, f)) for f in chunk_j_files],
                axis=1
            )
            combined_chunk = cudf.concat([chunk_i, chunk_j], axis=1)
            corr_chunk = combined_chunk.corr(method="spearman").to_numpy()
            
            # Extract the relevant parts of the correlation matrix
            corr_ij = corr_chunk[:end_i-start_i, end_i-start_i:]
            corr_ji = corr_chunk[end_i-start_i:, :end_i-start_i]
            
            # Fill the full correlation matrix
            correlation_matrix[start_i:end_i, start_j:end_j] = corr_ij
            correlation_matrix[start_j:end_j, start_i:end_i] = corr_ji

        print(f"Processed chunks i = {i + 1}, j = {j + 1}")
    
    print(f"Processed chunk {i + 1}/{num_chunks}")

print(f"Time to compute correlation matrix: {time.time() - start_time:.2f} seconds")

# Clean up column names by removing "_min_max_normalized.parquet"
column_names = [f.replace("_min_max_normalized.parquet", "") for f in parquet_files]

# Convert the correlation matrix to a pandas DataFrame with column names
correlation_df = pd.DataFrame(correlation_matrix, columns=column_names, index=column_names)

# Save the correlation matrix as a CSV file
output_path = "../analysis/spearman_correlation_matrix.csv"
correlation_df.to_csv(output_path)
print(f"Correlation matrix saved to {output_path}")