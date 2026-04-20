from dataclasses import dataclass


@dataclass
class DatasetConfig:
    dataset_name: str
    dataset_format: str
    seq_types: list[str]
