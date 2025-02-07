import pyarrow.parquet as pq
import pandas as pd

# File paths
parquet_file = "combined_matrices_2024-12-23.parquet"
output_csv = "last_row.csv"

# Read the Parquet file
print(f"Reading Parquet file: {parquet_file}", flush=True)
parquet_table = pq.read_table(parquet_file)

# Get the last row
print("Fetching the last row...", flush=True)
last_row = parquet_table.slice(parquet_table.num_rows - 1, 1).to_pandas()  # Slice the last row

# Save the last row as a CSV
print(f"Saving the last row to CSV: {output_csv}", flush=True)
last_row.to_csv(output_csv, index=False)

print(f"Last row saved successfully to {output_csv}", flush=True)
