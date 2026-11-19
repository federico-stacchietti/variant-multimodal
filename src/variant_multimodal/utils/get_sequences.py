from __future__ import annotations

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
OUTPUT_FOLDER: Path = (
    Path(__file__).resolve().parents[3] / "dataset_store" / "raw_files"
)

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


def generate_seqs(args) -> None:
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


def generate_classification_seqs(args) -> None:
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


def get_sequences_from_gnomad(args) -> None:
    import subprocess

    REPO_ID = args.hf_dir
    result = subprocess.run(
        ["hf", "download", f"{REPO_ID}", "--repo-type", "dataset"],
        check=True,
        capture_output=True,
        text=True,
    )
    data_path = result.stdout.strip()
    if args.filter == "initial8M":
        2+2
        # read data_path/pathogenic/..., 
        # select columns of interest
        # in ALT sequence remove bars TT|A|CC ?
        # add column pathogenic with a 1 everywhere
        # for file in data_path/snps
            # read polars and select columns of interest
            # select lines where last column contains promoter, UTR, miRNA, but not CDS
            # in ALT sequence remove bars TT|A|CC ?
            # add column pathogenic with a 0 everywhere
            # append vertically with previous dataframe  
        # save as a local parquet in repo?

def main():
    import argparse

    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    random = subparsers.add_parser("random")
    random.set_defaults(func=generate_seqs)

    random_classification = subparsers.add_parser("rand-class")
    random_classification.set_defaults(func=generate_classification_seqs)

    gnomad = subparsers.add_parser("gnomad")
    gnomad.add_argument("--hf-dir", default="leokim-l/ncDNA_sequences")
    gnomad.add_argument("--filter", choices=["initial8M"], default="initial8M")
    gnomad.set_defaults(func=get_sequences_from_gnomad)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
