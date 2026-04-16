from pathlib import Path

import torch
from transformers import (
    AutoConfig,
    AutoModelForMaskedLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from scripts.training.configs.run_base import RunConfig


def load_tokenizer(
    config: RunConfig,
) -> PreTrainedTokenizerBase:
    return AutoTokenizer.from_pretrained(
        config.model.effective_tokenizer_name,
        trust_remote_code=True,
        local_files_only=config.training_loop.local_files_only,
    )


def build_hf_masked_lm_model(config: RunConfig) -> PreTrainedModel:
    if config.model.init_mode == "pretrained":
        return AutoModelForMaskedLM.from_pretrained(
            config.model.model_name,
            trust_remote_code=True,
            local_files_only=config.training_loop.local_files_only,
        )
    if config.model.init_mode == "random":
        model_config = AutoConfig.from_pretrained(
            config.model.model_name,
            trust_remote_code=True,
            local_files_only=config.training_loop.local_files_only,
        )
        return AutoModelForMaskedLM.from_config(model_config, trust_remote_code=True)
    if config.model.init_mode == "checkpoint":
        if config.model.checkpoint_path is None:
            raise ValueError("checkpoint_path is required when init_mode='checkpoint'")
        return AutoModelForMaskedLM.from_pretrained(
            Path(config.model.checkpoint_path),
            trust_remote_code=True,
            local_files_only=True,
        )
    raise ValueError(f"Unsupported init_mode: {config.model.init_mode}")


def build_model(config: RunConfig, device: torch.device) -> PreTrainedModel:
    if config.model.model_backend != "hf":
        raise ValueError(f"Unsupported model_backend: {config.model.model_backend}")
    if config.model.task != "masked_lm":
        raise ValueError(f"Unsupported task: {config.model.task}")

    model = build_hf_masked_lm_model(config)
    return model.to(device) # type: ignore


def load_tokenizer_and_model(
    config: RunConfig,
    device: torch.device,
) -> tuple[PreTrainedTokenizerBase, PreTrainedModel]:
    tokenizer = load_tokenizer(config)
    model = build_model(config=config, device=device)
    return tokenizer, model
