import argparse
import time
from transformers import AutoTokenizer, AutoModelForMaskedLM
import torch
import polars as pl
from pathlib import Path
import os

from utils import get_current_timestamp

FILE_FORMAT: str = "parquet"
FILE_NAME: str = f"seqs.{FILE_FORMAT}"

DATASET_FOLDER: Path = Path(__file__).resolve().parent / "data"
DATASET_PATH: Path = DATASET_FOLDER / FILE_NAME

EMBEDDINGS_FOLDER: Path = Path(__file__).resolve().parent / "embeddings"

MODEL_NAME: str = "InstaDeepAI/nucleotide-transformer-v2-50m-multi-species"
MODEL_REVISION: str = "81b29e5786726d891dbf929404ef20adca5b36f1"
DEFAULT_BATCH_SIZE: int = 32

def load_file() -> pl.DataFrame:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"File not found: {DATASET_PATH}")
    if FILE_FORMAT == "parquet":
        return pl.read_parquet(DATASET_PATH)
    elif FILE_FORMAT == "csv":
        return pl.read_csv(DATASET_PATH)
    else:
        raise ValueError(f"Unsupported file format: {FILE_FORMAT}")

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    return parser.parse_args()

def select_device(device_arg: str) -> torch.device:
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        return torch.device("cuda")
    if device_arg == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if bool(mps and mps.is_available()):
        return torch.device("mps")
    return torch.device("cpu")

def tokenize_seqs(seqs: list[str], max_length: int | None) -> dict[str, torch.Tensor]:
    tokenizer_kwargs = {
        "return_tensors": "pt",
        "padding": True,
        "truncation": True,
    }
    if max_length is not None:
        tokenizer_kwargs["max_length"] = max_length
    return tokenizer.batch_encode_plus(seqs, **tokenizer_kwargs)

def get_outputs(inputs: dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    input_ids = inputs["input_ids"].to(device)
    attention_mask = input_ids != tokenizer.pad_token_id
    with torch.inference_mode():
        outputs = model(
            input_ids,
            attention_mask=attention_mask,
            encoder_attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )
    
    embeddings = outputs.hidden_states[-1].cpu()   # [B, T, D]
    
    return embeddings

def batched_embeddings(
    seqs: list[str],
    batch_size: int,
    max_length: int | None,
    device: torch.device,
    save_embeddings: bool = False,
    seq_type: str = "",
) -> torch.Tensor:
    all_embeddings: list[torch.Tensor] = []
    total_batches = (len(seqs) + batch_size - 1) // batch_size
    for batch_idx, start in enumerate(range(0, len(seqs), batch_size), start=1):
        batch_seqs = seqs[start : start + batch_size]
        batch_inputs = tokenize_seqs(seqs=batch_seqs, max_length=max_length)
        batch_embeddings = get_outputs(batch_inputs, device=device)
        all_embeddings.append(batch_embeddings)
        print(
            f"batch {batch_idx}/{total_batches}: "
            f"input_ids={tuple(batch_inputs['input_ids'].shape)} "
            f"embeddings={tuple(batch_embeddings.shape)}"
        )

    if save_embeddings:
        os.makedirs(EMBEDDINGS_FOLDER, exist_ok=True)
        payload = {
            "embeddings": all_embeddings,
            "seq_type": seq_type,
            "model_name": MODEL_NAME,
            "model_revision": MODEL_REVISION,
            "pooling": "masked_mean",
            "max_length": max_length,
            "created_at": time.time(),
        }
        torch.save(payload, EMBEDDINGS_FOLDER / f"{seq_type}_embeddings_{get_current_timestamp()}.pt")

    return torch.cat(all_embeddings, dim=0)

def masked_mean_pool(embeddings: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).float()
    masked_embeddings = embeddings * mask
    return masked_embeddings.sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)


    
if __name__ == "__main__":
    args = parse_args()
    device = select_device(args.device)
    print(f"loading model on {device}")
    load_start = time.time()
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        revision=MODEL_REVISION,
        trust_remote_code=True,
        local_files_only=args.local_files_only,
    )
    model = AutoModelForMaskedLM.from_pretrained(
        MODEL_NAME,
        revision=MODEL_REVISION,
        trust_remote_code=True,
        local_files_only=args.local_files_only,
    ).to(device)
    model.eval()
    print(f"model loaded in {time.time() - load_start:.2f}s")
    
    seqs = load_file()
    
    ref_seqs = seqs["ref"].head(args.limit).to_list() if args.limit is not None else seqs["ref"].to_list()
    alt_seqs = seqs["alt"].head(args.limit).to_list() if args.limit is not None else seqs["alt"].to_list()
    print(f"loaded {len(ref_seqs)} sequences from {DATASET_PATH}")
    
    ref_embeddings = batched_embeddings(
        seqs=ref_seqs,
        batch_size=args.batch_size,
        max_length=args.max_length,
        device=device,
        save_embeddings=True,
        seq_type="ref",
    )
    
    alt_embeddings = batched_embeddings(
        seqs=alt_seqs,
        batch_size=args.batch_size,
        max_length=args.max_length,
        device=device,
        save_embeddings=True,
        seq_type="alt",
    )
    
    
    print(ref_embeddings.shape)
    
