from dataclasses import dataclass

from variant_multimodal.training.configs.sub_configs.dataset_base import DatasetConfig
from variant_multimodal.training.configs.sub_configs.model_base import ModelConfig
from variant_multimodal.training.configs.sub_configs.training_loop_base import (
    TrainingLoopConfig,
)
from variant_multimodal.training.configs.sub_configs.optimizer_base import (
    OptimizerConfig,
)


@dataclass
class RunConfig:
    dataset: DatasetConfig
    model: ModelConfig
    training_loop: TrainingLoopConfig
    optimizer: OptimizerConfig
