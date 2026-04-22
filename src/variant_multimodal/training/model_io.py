from pathlib import Path

from torch.types import Device
from transformers import (
    AutoConfig,
    AutoModelForMaskedLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PretrainedConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from variant_multimodal.training.configs.run_base import RunConfig


def load_tokenizer(
    config: RunConfig,
) -> PreTrainedTokenizerBase:
    return AutoTokenizer.from_pretrained(
        config.model.effective_tokenizer_name,
        trust_remote_code=True,
        local_files_only=config.training_loop.local_files_only,
    )


def load_hf_config(config: RunConfig) -> PretrainedConfig:
    model_config = AutoConfig.from_pretrained(
        config.model.model_name,
        trust_remote_code=True,
        local_files_only=config.training_loop.local_files_only,
    )
    if config.model.config_overrides is not None:
        for key, value in config.model.config_overrides.items():
            setattr(model_config, key, value)
    return model_config


def get_hf_model_factory(task: str):
    if task == "masked_lm":
        return AutoModelForMaskedLM
    if task == "sequence_classification":
        return AutoModelForSequenceClassification
    raise ValueError(f"Unsupported task: {task}")


def build_hf_model(config: RunConfig) -> PreTrainedModel:
    model_factory = get_hf_model_factory(config.model.task)

    if config.model.init_mode == "pretrained":
        model_config = None
        if config.model.config_overrides is not None:
            model_config = load_hf_config(config)
        return model_factory.from_pretrained(
            config.model.model_name,
            config=model_config,
            trust_remote_code=True,
            local_files_only=config.training_loop.local_files_only,
        )
    if config.model.init_mode == "random":
        model_config = load_hf_config(config)
        return model_factory.from_config(model_config, trust_remote_code=True)
    if config.model.init_mode == "checkpoint":
        if config.model.checkpoint_path is None:
            raise ValueError("checkpoint_path is required when init_mode='checkpoint'")
        return model_factory.from_pretrained(
            Path(config.model.checkpoint_path),
            trust_remote_code=True,
            local_files_only=True,
        )
    raise ValueError(f"Unsupported init_mode: {config.model.init_mode}")


def build_model(config: RunConfig, device: Device) -> PreTrainedModel:
    if config.model.model_backend != "hf":
        raise ValueError(f"Unsupported model_backend: {config.model.model_backend}")

    model = build_hf_model(config)

    return model.to(device)  # type: ignore


def load_tokenizer_and_model(
    config: RunConfig,
    device: Device,
) -> tuple[PreTrainedTokenizerBase, PreTrainedModel]:
    tokenizer = load_tokenizer(config)
    model = build_model(config=config, device=device)
    return tokenizer, model
