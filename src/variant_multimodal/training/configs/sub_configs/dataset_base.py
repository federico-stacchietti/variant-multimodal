from dataclasses import dataclass


@dataclass
class DatasetConfig:
    dataset_name: str
    seq_types: list[str]
    identifier: str = ""
    processed_format: str = "hf"
    raw_format: str = "parquet"
    cache_raw_hf: bool = True
    cache_tokenized: bool = True
