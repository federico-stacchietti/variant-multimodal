import os
from pathlib import Path
import torch
from typing import Dict
import json
import polars as pl
from transformers import AutoModelForMaskedLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

def load_file(
    dataset_path: Path,
    dataset_format: str,
) -> pl.DataFrame:
    if not dataset_path.exists():
        raise FileNotFoundError(f"File not found: {dataset_path}")
    if dataset_format == "parquet":
        return pl.read_parquet(dataset_path)
    elif dataset_format == "csv":
        return pl.read_csv(dataset_path)
    else:
        raise ValueError(f"Unsupported file format: {dataset_format}")

def parse_sequences(
    dataset_path: Path,
    dataset_format: str,
    seq_types: list[str],
) -> Dict[str, list[str]]:
    df = load_file(dataset_path=dataset_path, dataset_format=dataset_format)
    seqs = {}
    
    for seq_type in seq_types:
        seqs[seq_type] = df[seq_type].to_list()
    
    print(f"Loaded {len(seqs[seq_types[0]])} sequences from {dataset_path}")
    return seqs

def get_model_embeddings_folder(embeddings_folder: Path, model_name: str) -> Path:
    model_slug = model_name.split("/")[-1]
    return embeddings_folder / model_slug

def is_complete_run(run_folder: Path, seq_types: list[str]) -> bool:
    if not (run_folder / "metadata.json").exists():
        return False
    return all((run_folder / f"{seq_type}_embeddings.pt").exists() for seq_type in seq_types)

def find_existing_run(
    model_name: str,
    embeddings_folder: Path,
    run_id: str,
    seq_types: list[str],
) -> Path | None:
    model_embeddings_folder = get_model_embeddings_folder(embeddings_folder=embeddings_folder, model_name=model_name)
    if not model_embeddings_folder.exists():
        return None

    for run_folder in sorted(model_embeddings_folder.iterdir()):
        if not run_folder.is_dir():
            continue
        if not run_folder.name.endswith(f".{run_id}"):
            continue
        if is_complete_run(run_folder, seq_types):
            return run_folder

    return None

def build_folders(
    model_name: str,
    embeddings_folder: Path,
    timestamp: str,
    run_id: str,
) -> tuple[Path, str]:
    os.makedirs(embeddings_folder, exist_ok=True)
    model_embeddings_folder = get_model_embeddings_folder(embeddings_folder=embeddings_folder, model_name=model_name)
    os.makedirs(model_embeddings_folder, exist_ok=True)
    current_embeddings_folder = model_embeddings_folder / f"{timestamp}.{run_id}"
    os.makedirs(current_embeddings_folder, exist_ok=True)
    return current_embeddings_folder, run_id

def load_tokenizer_and_model(
    tokenizer_name: str,
    model_name: str,
    device: torch.device,
    local_files_only: bool,
) -> tuple[PreTrainedTokenizerBase, PreTrainedModel]:
    
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name,
        trust_remote_code=True,
        local_files_only=local_files_only,
    )
    
    model = AutoModelForMaskedLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        local_files_only=local_files_only,
    ).to(device)
    
    return tokenizer, model

def load_embedding_payload(embedding_path: Path) -> dict:
    return torch.load(embedding_path, map_location="cpu", weights_only=True)

def load_run(run_folder: Path, seq_types: list[str]) -> dict:
    with open(run_folder / "metadata.json") as f:
        metadata = json.load(f)

    payloads = {
        seq_type: load_embedding_payload(run_folder / f"{seq_type}_embeddings.pt")
        for seq_type in seq_types
    }

    return {
        "run_folder": run_folder,
        "metadata": metadata,
        "payloads": payloads,
    }
