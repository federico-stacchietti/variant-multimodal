import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from variant_multimodal.training.configs.run_base import RunConfig


def to_jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: to_jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [to_jsonable(item) for item in value]
    return value


def config_to_jsonable(config: RunConfig) -> dict:
    return to_jsonable(asdict(config))


def build_run_folder(
    output_folder: Path,
    model_name: str,
    timestamp: str,
    run_id: str,
) -> Path:
    model_slug = model_name.split("/")[-1]
    run_folder = output_folder / model_slug / f"{timestamp}.{run_id}"
    os.makedirs(run_folder, exist_ok=True)
    return run_folder


def save_metadata(
    run_folder: Path,
    config: RunConfig,
    run_id: str,
) -> None:
    payload = {
        "config": config_to_jsonable(config),
        "run_id": run_id,
    }
    with open(run_folder / "metadata.json", "w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")


def save_checkpoint(
    run_folder: Path,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: dict,
) -> Path:
    checkpoint_folder = run_folder / f"checkpoint-epoch-{epoch}"
    os.makedirs(checkpoint_folder, exist_ok=True)
    try:
        model.save_pretrained(checkpoint_folder)
    except RuntimeError as error:
        if "shared tensors" not in str(error):
            raise
        model.save_pretrained(checkpoint_folder, safe_serialization=False)
    tokenizer.save_pretrained(checkpoint_folder)
    torch.save(
        {
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "metrics": metrics,
        },
        checkpoint_folder / "training_state.pt",
    )
    return checkpoint_folder
