import polars as pl

def load_seqs(file_path: str) -> pl.DataFrame:
    df = pl.read_csv(file_path)
    return df