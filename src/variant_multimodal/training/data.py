import random
from typing import cast

from datasets import Dataset as HFDataset
from torch.utils.data import DataLoader, Dataset as TorchDataset
from transformers import (
    PreTrainedTokenizerBase,
    DataCollatorForLanguageModeling,
    DataCollatorWithPadding,
)

from variant_multimodal.data.loader import get_processed_dataset_root, load_dataset
from variant_multimodal.data.tokenization import get_or_create_tokenized_datasets
from variant_multimodal.training.configs.run_base import RunConfig


def split_hf_dataset(
    dataset: HFDataset,
    validation_split: float,
    seed: int,
) -> tuple[HFDataset, HFDataset | None]:
    if not 0 <= validation_split < 1:
        raise ValueError(f"validation_split must be in [0, 1), got {validation_split}")

    if validation_split == 0:
        return dataset, None

    split = dataset.train_test_split(
        test_size=validation_split,
        seed=seed,
    )
    return split["train"], split["test"]


def build_tokenized_bundle_payload(
    config: RunConfig,
    text_column: str,
) -> dict[str, str | int | float | None]:
    payload = {
        "dataset_name": config.dataset.dataset_name,
        "identifier": config.dataset.identifier,
        "text_column": text_column,
        "tokenizer_name": config.model.effective_tokenizer_name,
        "max_length": config.training_loop.max_length,
        "task": config.model.task,
        "validation_split": config.training_loop.validation_split,
        "seed": config.training_loop.seed,
    }
    if config.model.task == "sequence_classification":
        payload["label_column"] = config.dataset.label_column
    return payload


def build_dataloaders(
    tokenizer: PreTrainedTokenizerBase,
    config: RunConfig,
) -> tuple[DataLoader, DataLoader | None]:
    if len(config.dataset.seq_types) != 1:
        raise ValueError("Training currently supports exactly one seq_type")

    dataset = load_dataset(
        dataset_name=config.dataset.dataset_name,
        config=config,
    )

    train_dataset, val_dataset = split_hf_dataset(
        dataset=dataset,
        validation_split=config.training_loop.validation_split,
        seed=config.training_loop.seed,
    )

    text_column = config.dataset.text_column
    processed_dataset_root = get_processed_dataset_root(config)

    train_dataset, val_tokenized = get_or_create_tokenized_datasets(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        tokenizer=tokenizer,
        task=config.model.task,
        text_column=text_column,
        max_length=config.training_loop.max_length,
        processed_dataset_root=processed_dataset_root,
        cache_payload=build_tokenized_bundle_payload(config, text_column),
        save_to_cache=config.dataset.cache_tokenized,
        label_column=config.dataset.label_column
        if config.model.task == "sequence_classification"
        else None,
    )
    train_dataset = train_dataset.with_format("torch")
    if val_tokenized is not None:
        val_tokenized = val_tokenized.with_format("torch")

    if config.model.task == "sequence_classification":
        collate = build_classification_collator(tokenizer=tokenizer)
    elif config.model.task == "masked_lm":
        collate = build_mlm_collator(
            tokenizer=tokenizer,
            mlm_probability=config.training_loop.mlm_probability,
        )
    else:
        raise ValueError(f"Unsupported task: {config.model.task}")

    train_dataset = cast(TorchDataset, train_dataset)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training_loop.batch_size,
        shuffle=True,
        collate_fn=collate,
        num_workers=config.training_loop.num_workers,
    )

    val_loader = None
    if val_tokenized is not None:
        val_tokenized = cast(TorchDataset, val_tokenized)
        val_loader = DataLoader(
            val_tokenized,
            batch_size=config.training_loop.batch_size,
            shuffle=False,
            collate_fn=collate,
            num_workers=config.training_loop.num_workers,
        )

    return train_loader, val_loader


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


def build_classification_collator(
    tokenizer: PreTrainedTokenizerBase,
):
    return DataCollatorWithPadding(
        tokenizer=tokenizer,
        return_tensors="pt",
    )


def build_mlm_collator(
    tokenizer: PreTrainedTokenizerBase,
    mlm_probability: float,
):
    return DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=mlm_probability,
        return_tensors="pt",
    )
