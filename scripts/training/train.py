import argparse
import hashlib
import importlib
import json
import random
from pathlib import Path

import torch

from scripts.training.checkpoints import build_run_folder, save_metadata
from scripts.training.data import build_dataloaders
from scripts.training.model_io import build_model, load_tokenizer
from scripts.training.trainer import train
from utils.misc import get_current_timestamp

DATASET_FOLDER: Path = Path(__file__).resolve().parents[1] / "data"


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if bool(mps and mps.is_available()):
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_run_id(hash_payload: dict, length: int = 8) -> str:
    raw = json.dumps(hash_payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:length]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--variant", type=str, default="default")
    return parser.parse_args()


def load_config(config_module: str, variant: str):
    module = importlib.import_module(f"scripts.training.configs.{config_module}")
    return module.CONFIGS[variant]


def run_training(config_module: str, variant: str = "default") -> dict:
    config = load_config(config_module=config_module, variant=variant)
    set_seed(config.training_loop.seed)
    device = select_device()
    timestamp = get_current_timestamp()
    
    dataset_name = config.dataset.dataset_name
    dataset_format = config.dataset.dataset_format
    seq_types = config.dataset.seq_types
    
    task = config.model.task
    init_mode = config.model.init_mode
    model_name = config.model.model_name
    model_backend = config.model.model_backend
    effective_tokenizer_name = config.model.effective_tokenizer_name
    
    mlm_probability = config.training_loop.mlm_probability
    max_length = config.training_loop.max_length
    output_folder = config.training_loop.output_folder

    dataset_path = DATASET_FOLDER / f"{dataset_name}.{dataset_format}"
    hash_payload = {
        "task": task,
        "init_mode": init_mode,
        "model_backend": model_backend,
        "model_name": model_name,
        "tokenizer_name": effective_tokenizer_name,
        "dataset_path": str(dataset_path),
        "seq_types": seq_types,
        "mlm_probability": mlm_probability,
        "max_length": max_length,
    }
    run_id = build_run_id(hash_payload)

    print(f"Loading tokenizer: {effective_tokenizer_name}")
    tokenizer = load_tokenizer(config)
    train_loader, val_loader = build_dataloaders(
        dataset_folder=DATASET_FOLDER,
        tokenizer=tokenizer,
        config=config,
    )
    print(f"Loading model: {model_name} with config: {variant}")
    model = build_model(config=config, device=device)

    run_folder = build_run_folder(
        output_folder=output_folder,
        model_name=model_name,
        timestamp=timestamp,
        run_id=run_id,
    )
    save_metadata(run_folder=run_folder, config=config, run_id=run_id)
    result = train(
        model=model,
        tokenizer=tokenizer,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device,
        run_folder=run_folder,
    )
    result["run_folder"] = run_folder
    return result


def main() -> None:
    args = parse_args()
    result = run_training(config_module=args.config, variant=args.variant)
    print(f"Finished training run: {result['run_folder']}")


if __name__ == "__main__":
    main()
