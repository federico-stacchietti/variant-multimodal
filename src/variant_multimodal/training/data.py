import random
from pathlib import Path

from torch.utils.data import DataLoader, Dataset
from transformers import DataCollatorForLanguageModeling, PreTrainedTokenizerBase

from variant_multimodal.training.configs.run_base import RunConfig
from variant_multimodal.utils.data_io import parse_sequences


class SequenceDataset(Dataset):
    def __init__(self, seqs: list[str]) -> None:
        self.seqs = seqs

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, index: int) -> str:
        return self.seqs[index]


def load_training_sequences(
    dataset_folder: Path,
    config: RunConfig,
) -> list[str]:
    dataset_path = (
        dataset_folder
        / f"{config.dataset.dataset_name}.{config.dataset.dataset_format}"
    )
    seqs_by_type = parse_sequences(
        dataset_path=dataset_path,
        dataset_format=config.dataset.dataset_format,
        seq_types=config.dataset.seq_types,
    )
    seqs: list[str] = []
    for seq_type in config.dataset.seq_types:
        seqs.extend(seqs_by_type[seq_type])
    return seqs


def split_sequences(
    seqs: list[str],
    validation_split: float,
    seed: int,
) -> tuple[list[str], list[str]]:
    if not 0 <= validation_split < 1:
        raise ValueError(f"validation_split must be in [0, 1), got {validation_split}")

    shuffled = list(seqs)
    random.Random(seed).shuffle(shuffled)
    val_size = int(len(shuffled) * validation_split)
    if val_size == 0:
        return shuffled, []
    return shuffled[val_size:], shuffled[:val_size]


def build_mlm_collator(
    tokenizer: PreTrainedTokenizerBase,
    mlm_probability: float,
    max_length: int | None,
):
    def tokenize_examples(examples: list[str]):
        tokenizer_kwargs = {
            "return_tensors": "pt",
            "padding": True,
            "truncation": True,
        }
        if max_length is not None:
            tokenizer_kwargs["max_length"] = max_length
        return tokenizer(examples, **tokenizer_kwargs)

    mlm_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=mlm_probability,
        return_tensors="pt",
    )

    def collate(examples: list[str]):
        tokenized = tokenize_examples(examples)
        features = [
            {key: value[index] for key, value in tokenized.items()}
            for index in range(len(examples))
        ]
        return mlm_collator(features)

    return collate


def build_dataloaders(
    dataset_folder: Path,
    tokenizer: PreTrainedTokenizerBase,
    config: RunConfig,
) -> tuple[DataLoader, DataLoader | None]:
    if config.model.task != "masked_lm":
        raise ValueError(f"Unsupported task: {config.model.task}")

    seqs = load_training_sequences(dataset_folder=dataset_folder, config=config)
    train_seqs, val_seqs = split_sequences(
        seqs=seqs,
        validation_split=config.training_loop.validation_split,
        seed=config.training_loop.seed,
    )
    collate = build_mlm_collator(
        tokenizer=tokenizer,
        mlm_probability=config.training_loop.mlm_probability,
        max_length=config.training_loop.max_length,
    )
    train_loader = DataLoader(
        SequenceDataset(train_seqs),
        batch_size=config.training_loop.batch_size,
        shuffle=True,
        collate_fn=collate,
        num_workers=config.training_loop.num_workers,
    )
    val_loader = None
    if val_seqs:
        val_loader = DataLoader(
            SequenceDataset(val_seqs),
            batch_size=config.training_loop.batch_size,
            shuffle=False,
            collate_fn=collate,
            num_workers=config.training_loop.num_workers,
        )
    return train_loader, val_loader
