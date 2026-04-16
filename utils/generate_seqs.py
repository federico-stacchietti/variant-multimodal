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
FILE_NAME: str = f"seqs2.{FILE_FORMAT}"
OUTPUT_FOLDER: Path = Path(__file__).resolve().parents[1] / "scripts" / "data"
OUTPUT_PATH: Path = OUTPUT_FOLDER / FILE_NAME

def generate_seqs() -> None:
    rng = random.Random(SEED)
    rows = []
    for _ in range(NUM_SEQS):
        ref = "".join(rng.choices(BASES, k=NUM_BASES))
        alt_base_choices = [base for base in BASES if base != ref[WINDOW_SIZE]]
        alt = (
            ref[:WINDOW_SIZE]
            + rng.choice(alt_base_choices)
            + ref[WINDOW_SIZE + 1:]
        )
        rows.append({
            "ref": ref,
            "alt": alt
        })
    
    df = pl.DataFrame(rows)
    if FILE_FORMAT == "parquet":
        df.write_parquet(OUTPUT_PATH)
    else:
        df.write_csv(OUTPUT_PATH)

if __name__ == "__main__":
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    generate_seqs()

