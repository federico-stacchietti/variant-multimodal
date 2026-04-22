from types import SimpleNamespace

from variant_multimodal.training.configs.run_base import RunConfig
from variant_multimodal.training.configs.sub_configs.dataset_base import DatasetConfig
from variant_multimodal.training.configs.sub_configs.model_base import ModelConfig
from variant_multimodal.training.configs.sub_configs.optimizer_base import (
    OptimizerConfig,
)
from variant_multimodal.training.configs.sub_configs.training_loop_base import (
    TrainingLoopConfig,
)
from variant_multimodal.training.model_io import load_hf_config


def make_run_config() -> RunConfig:
    return RunConfig(
        dataset=DatasetConfig(
            dataset_name="seqs",
            processed_format="parquet",
            seq_types=["ref"],
            text_column="ref",
        ),
        model=ModelConfig(
            model_name="test/model",
            config_overrides={
                "attention_probs_dropout_prob": 1e-12,
                "hidden_dropout_prob": 0.2,
            },
        ),
        training_loop=TrainingLoopConfig(local_files_only=True),
        optimizer=OptimizerConfig(),
    )


def test_load_hf_config_applies_config_overrides(monkeypatch):
    calls = []

    def dummy_from_pretrained(*args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(
            attention_probs_dropout_prob=0.0,
            hidden_dropout_prob=0.1,
        )

    monkeypatch.setattr(
        "variant_multimodal.training.model_io.AutoConfig.from_pretrained",
        dummy_from_pretrained,
    )

    model_config = load_hf_config(make_run_config())

    assert model_config.attention_probs_dropout_prob == 1e-12
    assert model_config.hidden_dropout_prob == 0.2

    assert calls == [
        (
            ("test/model",),
            {
                "trust_remote_code": True,
                "local_files_only": True,
            },
        )
    ]
