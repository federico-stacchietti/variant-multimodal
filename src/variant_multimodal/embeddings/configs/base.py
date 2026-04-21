from dataclasses import dataclass


@dataclass
class EmbeddingConfig:
    dataset_name: str
    seq_types: list[str]
    model_name: str
    dataset_identifier: str = ""
    processed_format: str = "hf"
    raw_format: str = "parquet"
    tokenizer_name: str | None = None
    batch_size: int = 32
    local_files_only: bool = False

    @property
    def effective_tokenizer_name(self) -> str:
        return self.tokenizer_name or self.model_name
