from dataclasses import dataclass

@dataclass
class ModelConfig:
    model_name: str
    tokenizer_name: str | None = None
    task: str = "masked_lm"
    model_backend: str = "hf"
    init_mode: str = "pretrained"
    checkpoint_path: str | None = None

    @property
    def effective_tokenizer_name(self) -> str:
        return self.tokenizer_name or self.model_name
    