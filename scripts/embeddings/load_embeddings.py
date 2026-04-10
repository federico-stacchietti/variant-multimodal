import argparse
import importlib
from pathlib import Path
import hashlib
import json
import torch

from utils.misc import get_current_timestamp
from scripts.embeddings.embeddings_io import (
    load_tokenizer_and_model,
    build_folders,
    find_existing_run,
    load_run,
)
from scripts.embeddings.generate_embeddings import run_embeddings
  
DATASET_FOLDER: Path = Path(__file__).resolve().parents[1] / "data"
EMBEDDINGS_FOLDER: Path = Path(__file__).resolve().parent / "artifacts"

def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if bool(mps and mps.is_available()):
        return torch.device("mps")
    return torch.device("cpu")

def build_run_id(hash_payload: dict, length: int = 8) -> str:
    raw = json.dumps(hash_payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:length]

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--variant", type=str, default="default")
    return parser.parse_args()

def load_config(config_module: str, variant: str):
    module = importlib.import_module(f"scripts.embeddings.configs.{config_module}")
    return module.CONFIGS[variant]

def load_or_generate_embeddings(config_module: str, variant: str = "default") -> dict:
    config = load_config(config_module, variant)
    
    dataset_name: str = config.dataset_name
    dataset_format: str = config.dataset_format
    batch_size: int = config.batch_size
    seq_types: list[str] = config.seq_types
    
    tokenizer_name: str = config.effective_tokenizer_name
    model_name: str = config.model_name
    local_files_only = config.local_files_only

    device = select_device()
    timestamp = get_current_timestamp()

    print(f"Loading model: {model_name} with config: {variant}")

    tokenizer, model = load_tokenizer_and_model(
        tokenizer_name=tokenizer_name,
        model_name=model_name,
        device=device,
        local_files_only=local_files_only
    )

    dataset_path: Path = DATASET_FOLDER / f"{dataset_name}.{dataset_format}"
    max_length = tokenizer.model_max_length

    hash_payload = {
        "model_name": model_name,
        "tokenizer_name": tokenizer_name,
        "dataset_path": str(dataset_path),
        "seq_types": seq_types,
        "max_length": max_length,
    }
    
    run_id = build_run_id(hash_payload=hash_payload)
    
    existing_run_folder = find_existing_run(
        embeddings_folder=EMBEDDINGS_FOLDER,
        model_name=model_name,
        run_id=run_id,
        seq_types=seq_types,
    )

    if existing_run_folder is not None:
        print(f"Embeddings already exist: {existing_run_folder}")
        return load_run(existing_run_folder, seq_types)
        
    json_payload = {
        "seq_types": seq_types,
        "batch_size": batch_size,
        "timestamp": timestamp,
        "model_name": model_name,
        "pooling": "masked_mean",
        "run_id": run_id,
        "hash_payload": hash_payload,
    }

    current_embeddings_folder, run_id = build_folders(
        embeddings_folder=EMBEDDINGS_FOLDER,
        model_name=model_name,
        timestamp=timestamp,
        run_id=run_id,
    )

    run_embeddings(
        config=config,
        variant=variant,
        tokenizer=tokenizer,
        model=model,
        device=device,
        dataset_folder=DATASET_FOLDER,
        timestamp=timestamp,
        run_id=run_id,
        current_embeddings_folder=current_embeddings_folder,
        json_payload=json_payload,
    )

    return load_run(current_embeddings_folder, seq_types)

def main():
    args = parse_args()
    variant = args.variant
    loaded = load_or_generate_embeddings(args.config, variant)
    print(f"Loaded embeddings from: {loaded['run_folder']}")
        
    
if __name__ == "__main__":
    main()
