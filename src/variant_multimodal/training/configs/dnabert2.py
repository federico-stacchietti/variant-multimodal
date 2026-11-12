from variant_multimodal.training.configs.run_base import RunConfig
from variant_multimodal.training.configs.sub_configs.dataset_base import DatasetConfig
from variant_multimodal.training.configs.sub_configs.model_base import ModelConfig
from variant_multimodal.training.configs.sub_configs.optimizer_base import (
    OptimizerConfig,
)
from variant_multimodal.training.configs.sub_configs.training_loop_base import (
    TrainingLoopConfig,
)

CONFIGS = {
    "default": RunConfig(
        dataset=DatasetConfig(
            dataset_name="seqs",
            processed_format="hf",
            # processed_format="parquet",
            seq_types=["ref"],
            text_column="ref",
            identifier="default",
        ),
        model=ModelConfig(
            model_name="zhihan1996/DNABERT-2-117M",
            config_overrides={
                "attention_probs_dropout_prob": 1e-12,
            },
        ),
        training_loop=TrainingLoopConfig(
            batch_size=128,
            num_epochs=1,
            validation_split=0.1,
            max_length=32,
        ),
        optimizer=OptimizerConfig(
            learning_rate=1e-5,
        ),
    ),
}
