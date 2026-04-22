import polars as pl
import random
from pathlib import Path
import os

SEED: int = 42

BASES: str = "ACGT"
WINDOW_SIZE: int = 256
NUM_BASES: int = WINDOW_SIZE * 2
NUM_SEQS: int = 1000

FILE_FORMAT: str = "parquet"
OUTPUT_FOLDER: Path = Path(__file__).resolve().parents[3] / "dataset_store" / "raw_files"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

def generate_seqs() -> None:
    rng = random.Random(SEED)
    rows = []
    for _ in range(NUM_SEQS):
        ref = "".join(rng.choices(BASES, k=NUM_BASES))
        alt_base_choices = [base for base in BASES if base != ref[WINDOW_SIZE]]
        alt = ref[:WINDOW_SIZE] + rng.choice(alt_base_choices) + ref[WINDOW_SIZE + 1 :]
        rows.append({"ref": ref, "alt": alt})

    df = pl.DataFrame(rows)

    output_path = OUTPUT_FOLDER / f"seqs.{FILE_FORMAT}"
    if FILE_FORMAT == "parquet":
        df.write_parquet(output_path)
    else:
        df.write_csv(output_path)


def generate_classification_seqs() -> None:
    rng = random.Random(SEED)
    rows = []
    for _ in range(NUM_SEQS):
        ref = "".join(rng.choices(BASES, k=NUM_BASES))
        alt_base_choices = [base for base in BASES if base != ref[WINDOW_SIZE]]
        alt = ref[:WINDOW_SIZE] + rng.choice(alt_base_choices) + ref[WINDOW_SIZE + 1 :]
        label = 1 if rng.random() < 0.5 else 0
        rows.append({"ref": ref, "alt": alt, "label": label})

    df = pl.DataFrame(rows)

    output_path = OUTPUT_FOLDER / f"class_seqs.{FILE_FORMAT}"

    if FILE_FORMAT == "parquet":
        df.write_parquet(output_path)
    else:
        df.write_csv(output_path)
