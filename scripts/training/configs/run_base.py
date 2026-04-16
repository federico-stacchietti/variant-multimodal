from dataclasses import dataclass

from scripts.training.configs.sub_configs.dataset_base import DatasetConfig
from scripts.training.configs.sub_configs.model_base import ModelConfig
from scripts.training.configs.sub_configs.training_loop_base import TrainingLoopConfig
from scripts.training.configs.sub_configs.optimizer_base import OptimizerConfig

@dataclass
class RunConfig:
    dataset: DatasetConfig
    model: ModelConfig
    training_loop: TrainingLoopConfig
    optimizer: OptimizerConfig
    