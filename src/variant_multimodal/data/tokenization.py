from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict, load_from_disk
from transformers import PreTrainedTokenizerBase

from variant_multimodal.data.cache import (
    build_tokenized_bundle_cache_path,
    find_existing_tokenized_bundle_cache_path,
    get_tokenized_split_path,
    write_cache_metadata,
)


def tokenize_mlm_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    text_column: str,
    max_length: int | None,
) -> Dataset:
    def tokenize_function(examples):
        tokenizer_kwargs: dict[str, Any] = {
            "truncation": True,
        }
        if max_length is not None:
            tokenizer_kwargs["max_length"] = max_length
        return tokenizer(examples[text_column], **tokenizer_kwargs)

    return dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset.column_names,
    )


def tokenize_sequence_classification_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    text_column: str,
    label_column: str,
    max_length: int | None,
) -> Dataset:
    def tokenize_function(examples):
        tokenizer_kwargs: dict[str, Any] = {
            "truncation": True,
        }
        if max_length is not None:
            tokenizer_kwargs["max_length"] = max_length

        tokenized = tokenizer(examples[text_column], **tokenizer_kwargs)
        tokenized["labels"] = examples[label_column]
        return tokenized

    columns_to_remove = [
        column for column in dataset.column_names if column != label_column
    ]

    return dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=columns_to_remove,
    )


def load_cached_tokenized_dataset(dataset_path: Path) -> Dataset:
    dataset = load_from_disk(str(dataset_path))
    if isinstance(dataset, DatasetDict):
        raise TypeError("Expected Dataset, got DatasetDict")
    return dataset


def get_or_create_tokenized_datasets(
    train_dataset: Dataset,
    val_dataset: Dataset | None,
    tokenizer: PreTrainedTokenizerBase,
    task: str,
    text_column: str,
    max_length: int | None,
    processed_dataset_root: Path,
    cache_payload: dict[str, Any],
    save_to_cache: bool,
    label_column: str | None = None,
) -> tuple[Dataset, Dataset | None]:
    existing_bundle_path = find_existing_tokenized_bundle_cache_path(
        processed_dataset_root=processed_dataset_root,
        payload=cache_payload,
    )
    if existing_bundle_path is not None:
        cached_train = load_cached_tokenized_dataset(
            get_tokenized_split_path(existing_bundle_path, "train")
        )
        val_path = get_tokenized_split_path(existing_bundle_path, "validation")
        cached_val = (
            load_cached_tokenized_dataset(val_path) if val_path.is_dir() else None
        )
        return cached_train, cached_val

    if task == "masked_lm":
        tokenized_train = tokenize_mlm_dataset(
            dataset=train_dataset,
            tokenizer=tokenizer,
            text_column=text_column,
            max_length=max_length,
        )
    elif task == "sequence_classification":
        if label_column is None:
            raise ValueError("label_column is required for sequence_classification")

        tokenized_train = tokenize_sequence_classification_dataset(
            dataset=train_dataset,
            tokenizer=tokenizer,
            text_column=text_column,
            max_length=max_length,
            label_column=label_column,
        )
    else:
        raise ValueError(f"Unknown task: {task}")

    tokenized_val = None
    if val_dataset is not None:
        if task == "masked_lm":
            tokenized_val = tokenize_mlm_dataset(
                dataset=val_dataset,
                tokenizer=tokenizer,
                text_column=text_column,
                max_length=max_length,
            )
        elif task == "sequence_classification":
            if label_column is None:
                raise ValueError("label_column is required for sequence_classification")

            tokenized_val = tokenize_sequence_classification_dataset(
                dataset=val_dataset,
                tokenizer=tokenizer,
                text_column=text_column,
                max_length=max_length,
                label_column=label_column,
            )

    if save_to_cache:
        bundle_path = build_tokenized_bundle_cache_path(
            processed_dataset_root=processed_dataset_root,
            payload=cache_payload,
        )
        bundle_path.parent.mkdir(parents=True, exist_ok=True)
        tokenized_train.save_to_disk(
            str(get_tokenized_split_path(bundle_path, "train"))
        )
        if tokenized_val is not None:
            tokenized_val.save_to_disk(
                str(get_tokenized_split_path(bundle_path, "validation"))
            )
        write_cache_metadata(bundle_path, cache_payload)

    return tokenized_train, tokenized_val
