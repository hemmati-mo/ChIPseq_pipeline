import pyarrow as pa
import pyarrow.csv as csv
import pyarrow.parquet as pq
import pandas as pd
import time

def csv_to_parquet_large(input_csv, output_parquet, chunksize=1_000_000):
    """
    Converts a large CSV file to a Parquet file in an efficient way by processing in chunks.
    Forces all columns to be interpreted as float64.

    Args:
        input_csv (str): Path to the input CSV file.
        output_parquet (str): Path to the output Parquet file.
        chunksize (int): Approximate number of rows per chunk.

    Returns:
        None
    """
    print(f"Starting CSV to Parquet conversion...", flush=True)
    print(f"Input CSV: {input_csv}", flush=True)
    print(f"Output Parquet: {output_parquet}", flush=True)
    print(f"Chunk size: {chunksize} rows per batch", flush=True)

    start_time = time.time()

    # Step 1: Read the header of the CSV to get column names
    column_names = pd.read_csv(input_csv, nrows=0).columns.tolist()  # Read only the header
    print(f"Column Names: {column_names}", flush=True)

    # Step 2: Create a dictionary mapping all columns to float64
    column_types = {col: "float64" for col in column_names}

    # Step 3: Define ConvertOptions with all columns as float64
    convert_options = csv.ConvertOptions(column_types=column_types)

    # Open the input CSV file in binary mode
    with open(input_csv, 'rb') as csv_file:  # Binary mode required
        print(f"Opening input CSV file: {input_csv}...", flush=True)

        # Create a CSV reader with PyArrow
        csv_reader = csv.open_csv(
            csv_file,
            read_options=csv.ReadOptions(block_size=chunksize),
            convert_options=convert_options
        )

        # Initialize a Parquet writer
        parquet_writer = None

        try:
            chunk_idx = 0
            while True:
                # Read the next batch from the CSV
                batch = csv_reader.read_next_batch()  # Read the next chunk of rows
                if batch is None:
                    break  # No more data to read
                
                print(f"Processing chunk {chunk_idx + 1}...", flush=True)

                # Initialize the writer on the first batch
                if parquet_writer is None:
                    print(f"Initializing Parquet writer with schema from the first batch...", flush=True)
                    parquet_writer = pq.ParquetWriter(output_parquet, batch.schema)

                # Write the current batch to the Parquet file
                parquet_writer.write_table(pa.Table.from_batches([batch]))
                print(f"Chunk {chunk_idx + 1} written to Parquet.", flush=True)

                chunk_idx += 1

        finally:
            # Close the writer
            if parquet_writer:
                print("Closing Parquet writer...", flush=True)
                parquet_writer.close()

    total_time = time.time() - start_time

    # Print total processing time
    print(f"\nTotal time for CSV to Parquet conversion: {total_time:.2f} seconds", flush=True)

# Example Usage
input_csv = "../combined_matrices_2024-12-23.csv"
output_parquet = "combined_matrices_2024-12-23.parquet"

# Convert the CSV to Parquet
csv_to_parquet_large(input_csv, output_parquet, chunksize=100_000_000)
