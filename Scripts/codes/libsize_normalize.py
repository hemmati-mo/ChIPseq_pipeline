import cudf
import pandas as pd
import pyarrow.parquet as pq
import argparse
import os
import time

def libsize_normalization(parquet_file, labels_file, output_directory, column_name, lib_size_column, suffix=None, chunk_size=50):
    """
    Performs library size normalization on Parquet columns based on values from a labels CSV file.

    Args:
        parquet_file (str): Path to input Parquet file.
        labels_file (str): Path to CSV file with library size values.
        output_directory (str): Directory where normalized columns should be saved.
        column_name (str): Column name in labels file corresponding to Parquet columns.
        lib_size_column (str): Column name in labels file containing library size values.
        suffix (str or None): Optional suffix for output file names. If None, saves as original column name.
        chunk_size (int): Number of columns to process in each batch.
    
    Returns:
        None
    """

    print(f"Starting library size normalization...", flush=True)
    print(f"Input Parquet: {parquet_file}", flush=True)
    print(f"Labels File: {labels_file}", flush=True)
    print(f"Output Directory: {output_directory}", flush=True)
    print(f"Column Name Field: {column_name}", flush=True)
    print(f"Library Size Field: {lib_size_column}", flush=True)
    print(f"Output Suffix: {suffix if suffix else '(None - using exact column names)'}", flush=True)
    print(f"Chunk Size: {chunk_size} columns per batch", flush=True)

    # Ensure output directory exists
    os.makedirs(output_directory, exist_ok=True)

    # Step 1: Read the labels file to get library sizes
    start_time = time.time()
    print("Reading the labels file...", flush=True)
    
    labels_df = pd.read_csv(labels_file, dtype={column_name: str, lib_size_column: float})
    
    # Extract required columns
    lib_sizes = labels_df[[column_name, lib_size_column]].dropna()
    print(f"Labels file read in {time.time() - start_time:.2f} seconds.", flush=True)

    # Step 2: Read Parquet metadata to get column names
    start_time = time.time()
    print("Reading Parquet metadata to get column names...", flush=True)
    
    parquet_metadata = pq.read_schema(parquet_file)  # Read schema only
    parquet_columns = parquet_metadata.names  # Get column names
    
    print(f"Columns detected: {len(parquet_columns)}", flush=True)
    print(f"Parquet metadata read in {time.time() - start_time:.2f} seconds.", flush=True)

    # Verify if all Parquet columns are present in the labels file
    missing_columns = [col for col in parquet_columns if col not in lib_sizes[column_name].to_list()]
    if missing_columns:
        print(f"Error: The following columns are missing in the labels file:\n{missing_columns}", flush=True)
        raise ValueError("Mismatch between Parquet columns and labels file.")
    else:
        print("All columns are accounted for in the labels file.", flush=True)

    # Step 3: Normalize columns in chunks and save each column separately
    print(f"Processing columns in chunks of {chunk_size}...", flush=True)
    overall_start_time = time.time()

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
            lib_size = lib_sizes.loc[lib_sizes[column_name] == col, lib_size_column].values[0]

            if pd.isna(lib_size) or lib_size == 0:
                print(f"Skipping column {col} due to invalid library size.", flush=True)
                continue
            
            # Normalize the column
            chunk_data[col] = chunk_data[col] / float(lib_size)

            # Determine output filename
            output_filename = f"{col}{suffix}.parquet" if suffix else f"{col}.parquet"
            output_file = os.path.join(output_directory, output_filename)
            chunk_data[[col]].to_parquet(output_file)

            print(f"Saved normalized column '{col}' to {output_file} in {time.time() - col_start_time:.2f} seconds.", flush=True)

        print(f"Chunk {chunk_start} to {chunk_end - 1} processed in {time.time() - chunk_start_time:.2f} seconds.", flush=True)

    print(f"Normalization completed for all columns in {time.time() - overall_start_time:.2f} seconds.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Normalize Parquet columns using library size values.")
    parser.add_argument("-i", "--input", required=True, help="Path to input Parquet file")
    parser.add_argument("-l", "--labels", required=True, help="Path to CSV file with library sizes")
    parser.add_argument("-o", "--output", required=True, help="Path to output directory")
    parser.add_argument("-cn", "--column-name", required=True, help="Column name in labels file corresponding to Parquet columns")
    parser.add_argument("-ls", "--lib-size-column", required=True, help="Column name in labels file containing library size values")
    parser.add_argument("-s", "--suffix", default=None, help="Optional suffix for output file names (e.g., '_normalized')")
    parser.add_argument("-c", "--chunk-size", type=int, default=50, help="Number of columns to process in each batch (default: 50)")

    args = parser.parse_args()

    libsize_normalization(
        args.input,
        args.labels,
        args.output,
        args.column_name,
        args.lib_size_column,
        args.suffix,
        args.chunk_size
    )
