# Starting in a straightforward way, to be ported to the whole repo structure in due time
#  uv run src/variant_multimodal/evaluation/forward_pass_ntv3.py


import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer
import time
from huggingface_hub import get_token
from pathlib import Path
from datasets import load_dataset
import pyarrow as pa
import pyarrow.parquet as pq

# -----------------------------------------
# Preparation
# -----------------------------------------

DATASET_PATH = (
    "/Users/leonardo/git/variant-multimodal/dataset_store/raw_files/local_seqs.parquet"
)
SEQUENCE_LENGTH = 1024
VARIANT_POSITION = 512
BATCH_SIZE = 32
OUTPUT_PATH = Path("ntv3_predictions.parquet")
MAX_SEQUENCES = 40_000  # Set to None for all sequences


if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print(f"Using device: {device}")


hf_token = get_token()
repo = "InstaDeepAI/NTv3_pretrained"
model = (
    AutoModelForMaskedLM.from_pretrained(repo, trust_remote_code=True, token=hf_token)
    .eval()
    .to(device)
)

tokenizer = AutoTokenizer.from_pretrained(repo, trust_remote_code=True, token=hf_token)

assert tokenizer.mask_token_id is not None, "No mask token available"

dataset = load_dataset(
    "parquet",
    data_files=str(DATASET_PATH),
    split="train",
    streaming=True,
)

# -----------------------------
# Prediction
# -----------------------------


def predict_batch(sequences, labels):
    # Keep first 1024 nucleotides.
    # sequences = [s[:SEQUENCE_LENGTH] for s in sequences]

    # if any(len(s) != SEQUENCE_LENGTH for s in sequences):
    #     lengths = [len(s) for s in sequences]

    #     if any(length != SEQUENCE_LENGTH for length in lengths):
    #         print("Unexpected sequence lengths:", lengths)
    #         print("Example sequences:", [(len(s), s[:20]) for s in sequences])
    #         raise ValueError("Unexpected sequence length")

    batch = tokenizer(
        sequences,
        return_tensors="pt",
        padding=False,
        add_special_tokens=False,
    )

    input_ids = batch["input_ids"].to(device)

    # Save original ALT tokens.
    alt_ids = input_ids[:, VARIANT_POSITION].clone()

    # Mask the variant position.
    masked_ids = input_ids.clone()
    masked_ids[:, VARIANT_POSITION] = tokenizer.mask_token_id

    with torch.inference_mode():
        outputs = model(input_ids=masked_ids)

        probabilities = torch.softmax(
            outputs.logits[:, VARIANT_POSITION, :],
            dim=-1,
        )

        alt_probabilities = probabilities.gather(
            1,
            alt_ids.unsqueeze(1),
        ).squeeze(1)

    return list(
        zip(
            alt_probabilities.float().cpu().tolist(),
            labels,
        )
    )


# -----------------------------
# Main loop
# -----------------------------

sequences = []
labels = []
processed = 0
writer = None
skipped = 0
start = time.perf_counter()

try:
    for row in dataset:
        sequence = row["alt_sequence"][:SEQUENCE_LENGTH]

        if len(sequence) != SEQUENCE_LENGTH:
            skipped += 1
            continue

        sequences.append(sequence)
        labels.append(row["pathogenic"])

        if len(sequences) < BATCH_SIZE:
            if MAX_SEQUENCES is not None and (
                processed + len(sequences) >= MAX_SEQUENCES
            ):
                break
            continue

        predictions = predict_batch(sequences, labels)

        table = pa.table(
            {
                "alt_probability": [p for p, _ in predictions],
                "pathogenic": [label for _, label in predictions],
            }
        )

        if writer is None:
            writer = pq.ParquetWriter(OUTPUT_PATH, table.schema)

        writer.write_table(table)

        processed += len(sequences)
        sequences = []
        labels = []

        if processed % 100 == 0:
            elapsed = time.perf_counter() - start
            print(
                f"Processed {processed:,} sequences | "
                f"{processed / elapsed:.1f} sequences/sec | "
                f"{elapsed:.1f}s elapsed"
            )

        if MAX_SEQUENCES is not None and processed >= MAX_SEQUENCES:
            break

    # Process final partial batch
    if sequences:
        predictions = predict_batch(sequences, labels)

        table = pa.table(
            {
                "alt_probability": [p for p, _ in predictions],
                "pathogenic": [label for _, label in predictions],
            }
        )

        if writer is None:
            writer = pq.ParquetWriter(OUTPUT_PATH, table.schema)

        writer.write_table(table)
        processed += len(sequences)

finally:
    if writer is not None:
        writer.close()

elapsed = time.perf_counter() - start

if device.type == "mps":
    torch.mps.synchronize()


print(f"\nFinished: {processed:,} sequences")
print(f"Skipped sequences: {skipped:,}")
print(f"Elapsed: {elapsed:.1f} seconds")
print(f"Throughput: {processed / elapsed:.1f} sequences/sec")
print(f"Results saved to {OUTPUT_PATH}")


# 11 is the size of the vocabulary, 512 the sequence length
# print(out.embedding.shape)  # (1, 512, 1024)  one vector per base
# print(out.logits.shape)  # (1, 512, 11)    masked-token prediction
# probabilities = torch.softmax(out.logits, dim=-1)
# print(
#     probabilities.shape
# )  # (1, 512, 11) <--- Here I can pick ref and alt and do a likelihood ratio!
# Running through 406 pathogenic and 8M non pathogenic sequences and get a distribution plot (normalized) of LLR
# as in fig 2a here https://www.nature.com/articles/s41588-023-01465-0/figures/2 might be a nice first step
