# Variant Multimodal

Fine-tuning and embedding utilities for genomic language models on reference and
alternate DNA sequences.

Supported masked-language-model workflows:

- NT-v2: `InstaDeepAI/nucleotide-transformer-v2-50m-multi-species`
- DNABERT-2: `zhihan1996/DNABERT-2-117M`

GPN-MSA is not included in the current path because it expects
multiple-sequence-alignment inputs, not single sequence strings.

## Setup

```bash
uv sync --dev
```

The local environment uses CUDA PyTorch. CI installs CPU PyTorch for fast tests.

## Data

Sequences can be downloaded with (`leokim-l/ncDNA_sequences` is the default argument)

```bash
uv run get-seqs gnomad [--hf-dir leokim-l/ncDNA_sequences]
```
This uses the Python package `huggingface_hub` in the background, which needs to be installed separately. Internally, it is called via its `hf` [CLI](https://huggingface.co/docs/huggingface_hub/guides/cli). Before running this you will need to authenticate via
```bash
hf auth login
```
with the appropriate token is in place.

Dummy sequences (ref/alt) can be generated with:

```bash
uv run get-seqs random
uv run get-seqs rand-class # for classification
```
These will be located in `dataset_store/`, for example:

```text
dataset_store/seqs.parquet
```

Training uses the `ref` column (for now). Embedding generation uses `ref` and `alt`.

## Commands

It is possible to fine-tune or train from scratch. Training runs and configurations can be added and modified in src/variant_multimodal/training/configs.

Train NT-v2:

```bash
uv run train --config ntv2
```

Train DNABERT-2:

```bash
uv run train --config dnabert2
```

Generate NT-v2 embeddings:

```bash
uv run embed --config ntv2
```

Run tests:

```bash
uv run pytest
```

## Layout

```text
src/variant_multimodal/
  training/      MLM training, configs, checkpoints
  embeddings/    embedding generation
  utils/         shared helpers
tests/           fast unit tests
data/            local datasets
```

## Notes

DNABERT-2 needs small compatibility fixes:

- `torch>=2.6` for safe `.bin` loading in recent `transformers`

Artifacts are written under:

```text
src/variant_multimodal/training/artifacts/
src/variant_multimodal/embeddings/artifacts/
```
