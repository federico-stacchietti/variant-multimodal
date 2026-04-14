from dataclasses import dataclass

@dataclass
class TrainerConfig:
    model_name: str
    tokenizer_name: str | None
    dataset_name: str
    dataset_format: str
    seq_types: list[str]
    batch_size: int = 32
    learning_rate: float = 1e-5
    num_epochs: int = 5
    seed: int = 42
    local_files_only: bool = False

    @property
    def effective_tokenizer_name(self) -> str:
        return self.tokenizer_name or self.model_name
        