from transformers import PreTrainedTokenizerBase, PreTrainedModel, BatchEncoding
from pathlib import Path
import json
import torch
from torch.types import Device

from variant_multimodal.data.loader import load_dataset_by_name
from variant_multimodal.embeddings.configs.base import EmbeddingConfig


def tokenize_seqs(
    seqs: list[str],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int | None,
) -> BatchEncoding:
    tokenizer_kwargs = {
        "return_tensors": "pt",
        "padding": True,
        "truncation": True,
    }
    if max_length is not None:
        tokenizer_kwargs["max_length"] = max_length
    return tokenizer(seqs, **tokenizer_kwargs)


def get_outputs(
    inputs: BatchEncoding,
    model: PreTrainedModel,
    device: Device,
) -> torch.Tensor:
    input_ids = inputs.input_ids.to(device)
    attention_mask = inputs.attention_mask.to(device)

    with torch.inference_mode():
        outputs = model(
            input_ids,
            attention_mask=attention_mask,
            encoder_attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )

    embeddings = outputs.hidden_states[-1].cpu()

    return embeddings


def batched_embeddings(
    seqs: list[str],
    tokenizer: PreTrainedTokenizerBase,
    model: PreTrainedModel,
    batch_size: int,
    max_length: int | None,
    device: Device,
    timestamp: str,
    model_name: str,
    current_embeddings_folder: Path,
    run_id: str,
    seq_type: str = "",
) -> None:
    all_embeddings: list[torch.Tensor] = []
    total_batches = (len(seqs) + batch_size - 1) // batch_size
    print(f"Generating embeddings sequence: {seq_type}")
    for batch_idx, start in enumerate(range(0, len(seqs), batch_size), start=1):
        batch_seqs = seqs[start : start + batch_size]
        batch_inputs = tokenize_seqs(
            seqs=batch_seqs,
            tokenizer=tokenizer,
            max_length=max_length,
        )
        batch_embeddings = get_outputs(
            inputs=batch_inputs,
            model=model,
            device=device,
        )
        pooled_embeddings = masked_mean_pool(
            batch_embeddings, batch_inputs.attention_mask
        )
        all_embeddings.append(pooled_embeddings)
        if batch_idx % 10 == 0:
            print(f"Batch: {batch_idx}/{total_batches}")
    print()

    pt_payload = {
        "embeddings": all_embeddings,
        "seq_type": seq_type,
        "batch_size": batch_size,
        "timestamp": timestamp,
        "model_name": model_name,
        "pooling": "masked_mean",
        "max_length": max_length,
        "run_id": run_id,
    }

    torch.save(pt_payload, current_embeddings_folder / f"{seq_type}_embeddings.pt")


def masked_mean_pool(
    embeddings: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).float()
    masked_embeddings = embeddings * mask
    return masked_embeddings.sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)


def combined_embeddings(
    ref_embeddings: torch.Tensor,
    alt_embeddings: torch.Tensor,
) -> torch.Tensor:
    return torch.cat([ref_embeddings, alt_embeddings], dim=1)  # pyright: ignore[reportPrivateImportUsage]


def run_embeddings(
    config: EmbeddingConfig,
    variant: str,
    tokenizer: PreTrainedTokenizerBase,
    model: PreTrainedModel,
    device: Device,
    timestamp: str,
    run_id: str,
    current_embeddings_folder: Path,
    json_payload: dict,
):
    dataset_name: str = config.dataset_name
    dataset_identifier: str = config.dataset_identifier
    processed_format: str = config.processed_format
    raw_format: str = config.raw_format
    batch_size: int = config.batch_size
    seq_types: list[str] = config.seq_types

    model_name: str = config.model_name

    max_length = tokenizer.model_max_length

    dataset = load_dataset_by_name(
        dataset_name=dataset_name,
        identifier=dataset_identifier,
        processed_format=processed_format,
        raw_format=raw_format,
    )
    seqs_dict = {seq_type: dataset[seq_type] for seq_type in seq_types}

    with open(current_embeddings_folder / "metadata.json", "w") as f:
        json.dump(json_payload, f, indent=2, sort_keys=True)
        f.write("\n")

    for seq_type, seqs in seqs_dict.items():
        batched_embeddings(
            seqs=seqs,
            tokenizer=tokenizer,
            model=model,
            batch_size=batch_size,
            max_length=max_length,
            device=device,
            timestamp=timestamp,
            model_name=model_name,
            current_embeddings_folder=current_embeddings_folder,
            run_id=run_id,
            seq_type=seq_type,
        )
