from pathlib import Path

from datasets import Dataset, DatasetDict, load_from_disk

from variant_multimodal.data.io import load_file
from variant_multimodal.training.configs.run_base import RunConfig


DATASETS_FOLDER: Path = Path(__file__).resolve().parents[3] / "dataset_store"
RAW_DATASETS_FOLDER: Path = DATASETS_FOLDER / "raw_files"
PROCESSED_DATASETS_FOLDER: Path = DATASETS_FOLDER / "processed"


def get_effective_dataset_id_from_parts(
    dataset_name: str,
    identifier: str = "",
) -> str:
    if identifier:
        return f"{dataset_name}_{identifier}"
    return dataset_name


def get_effective_dataset_id(config: RunConfig) -> str:
    return get_effective_dataset_id_from_parts(
        dataset_name=config.dataset.dataset_name,
        identifier=config.dataset.identifier,
    )


def get_raw_dataset_path_from_parts(
    dataset_name: str,
    raw_format: str,
) -> Path:
    return RAW_DATASETS_FOLDER / f"{dataset_name}.{raw_format}"


def get_raw_dataset_path(config: RunConfig) -> Path:
    return get_raw_dataset_path_from_parts(
        dataset_name=config.dataset.dataset_name,
        raw_format=config.dataset.raw_format,
    )


def get_processed_dataset_root_from_parts(
    dataset_name: str,
    identifier: str = "",
) -> Path:
    return (
        PROCESSED_DATASETS_FOLDER
        / dataset_name
        / get_effective_dataset_id_from_parts(dataset_name, identifier)
    )


def get_processed_dataset_root(config: RunConfig) -> Path:
    return get_processed_dataset_root_from_parts(
        dataset_name=config.dataset.dataset_name,
        identifier=config.dataset.identifier,
    )


def get_processed_hf_path_from_parts(
    dataset_name: str,
    identifier: str = "",
) -> Path:
    return get_processed_dataset_root_from_parts(dataset_name, identifier) / "hf"


def get_processed_hf_path(config: RunConfig) -> Path:
    return get_processed_hf_path_from_parts(
        dataset_name=config.dataset.dataset_name,
        identifier=config.dataset.identifier,
    )


def build_hf_dataset(
    raw_dataset_path: Path,
    raw_format: str,
    processed_dataset_folder: Path,
):
    df = load_file(raw_dataset_path, raw_format)
    processed_dataset_folder.mkdir(parents=True, exist_ok=True)
    dataset = Dataset.from_polars(df)
    dataset.save_to_disk(str(processed_dataset_folder))


def load_processed_dataset(
    processed_format: str,
    processed_dataset_folder: Path,
) -> Dataset:
    if processed_format != "hf":
        raise ValueError(f"Unsupported dataset format: {processed_format}")

    dataset = load_from_disk(str(processed_dataset_folder))
    if isinstance(dataset, DatasetDict):
        raise TypeError("Expected Dataset, got DatasetDict")

    return dataset


def load_dataset_by_name(
    dataset_name: str,
    raw_format: str = "parquet",
    processed_format: str = "hf",
    identifier: str = "",
) -> Dataset:
    raw_dataset_path = get_raw_dataset_path_from_parts(
        dataset_name=dataset_name,
        raw_format=raw_format,
    )

    if not raw_dataset_path.is_file():
        raise FileNotFoundError(f"Dataset {dataset_name} not found in raw files")

    if processed_format != "hf":
        raise ValueError(f"Unsupported dataset format: {processed_format}")

    processed_dataset_folder = get_processed_hf_path_from_parts(
        dataset_name=dataset_name,
        identifier=identifier,
    )

    if not processed_dataset_folder.exists():
        build_hf_dataset(
            raw_dataset_path=raw_dataset_path,
            raw_format=raw_format,
            processed_dataset_folder=processed_dataset_folder,
        )

    return load_processed_dataset(processed_format, processed_dataset_folder)


def load_dataset(
    dataset_name: str,
    config: RunConfig,
) -> Dataset:
    return load_dataset_by_name(
        dataset_name=dataset_name,
        raw_format=config.dataset.raw_format,
        processed_format=config.dataset.processed_format,
        identifier=config.dataset.identifier,
    )
