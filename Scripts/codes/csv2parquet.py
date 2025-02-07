import pyarrow as pa
import pyarrow.csv as csv
import pyarrow.parquet as pq
import pandas as pd
import argparse
import time
import os

def csv_to_parquet_large(input_csv, output_parquet, chunksize=1_000_000):
    """
    Converts a large CSV file to a Parquet file efficiently using PyArrow, processing in chunks.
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

    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_parquet), exist_ok=True)

    # Read the header of the CSV to get column names
    column_names = pd.read_csv(input_csv, nrows=0).columns.tolist()
    print(f"Column Names: {column_names}", flush=True)

    # Define column types (force float64)
    column_types = {col: "float64" for col in column_names}
    convert_options = csv.ConvertOptions(column_types=column_types)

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
        chunk_idx = 0

        try:
            while True:
                try:
                    batch = csv_reader.read_next_batch()
                    if batch.num_rows == 0:
                        print("No more data to read.", flush=True)
                        break  # No more data
                
                    print(f"Processing chunk {chunk_idx + 1}...", flush=True)

                    # Initialize the writer on the first batch
                    if parquet_writer is None:
                        print(f"Initializing Parquet writer with schema from the first batch...", flush=True)
                        parquet_writer = pq.ParquetWriter(output_parquet, batch.schema)

                    # Write the current batch to the Parquet file
                    parquet_writer.write_table(pa.Table.from_batches([batch]))
                    print(f"Chunk {chunk_idx + 1} written to Parquet.", flush=True)

                    chunk_idx += 1

                except StopIteration:
                    print("All CSV data has been processed. No more chunks to read.", flush=True)
                    break

        finally:
            # Close the writer
            if parquet_writer:
                print("Closing Parquet writer...", flush=True)
                parquet_writer.close()

    total_time = time.time() - start_time
    print(f"\nTotal time for CSV to Parquet conversion: {total_time:.2f} seconds", flush=True)

    # Verify that the Parquet file was created and is not empty
    if os.path.exists(output_parquet):
        print(f"Parquet file created at: {output_parquet}", flush=True)
        try:
            parquet_file = pq.ParquetFile(output_parquet)
            print(f"Parquet file metadata: {parquet_file.metadata}", flush=True)
        except Exception as e:
            print(f"Error reading Parquet file: {e}", flush=True)
    else:
        print(f"Error: Parquet file was not created at {output_parquet}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert large CSV files to Parquet efficiently.")
    parser.add_argument("-i", "--input", required=True, help="Path to input CSV file")
    parser.add_argument("-o", "--output", required=True, help="Path to output Parquet file")
    parser.add_argument("-c", "--chunksize", type=int, default=1_000_000, help="Number of rows per chunk (default: 1,000,000)")

    args = parser.parse_args()

    csv_to_parquet_large(args.input, args.output, args.chunksize)