import polars as pl
from pathlib import Path
from typing import Dict

def load_file(
    dataset_path: Path,
    dataset_format: str,
) -> pl.DataFrame:
    if not dataset_path.exists():
        raise FileNotFoundError(f"File not found: {dataset_path}")
    if dataset_format == "parquet":
        return pl.read_parquet(dataset_path)
    elif dataset_format == "csv":
        return pl.read_csv(dataset_path)
    else:
        raise ValueError(f"Unsupported file format: {dataset_format}")

def parse_sequences(
    dataset_path: Path,
    dataset_format: str,
    seq_types: list[str],
) -> Dict[str, list[str]]:
    df = load_file(dataset_path=dataset_path, dataset_format=dataset_format)
    seqs = {}
    
    for seq_type in seq_types:
        seqs[seq_type] = df[seq_type].to_list()
    
    print(f"Loaded {len(seqs[seq_types[0]])} sequences from {dataset_path}")
    return seqs