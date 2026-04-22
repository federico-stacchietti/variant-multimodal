from dataclasses import dataclass


@dataclass
class DatasetConfig:
    dataset_name: str
    seq_types: list[str]
    text_column: str
    label_column: str | None = None
    identifier: str = ""
    processed_format: str = "hf"
    raw_format: str = "parquet"
    cache_raw_hf: bool = True
    cache_tokenized: bool = True
