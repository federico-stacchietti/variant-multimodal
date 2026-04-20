from dataclasses import dataclass, field
from typing import Any


@dataclass
class OptimizerConfig:
    optimizer_name: str = "adamw"
    learning_rate: float = 1e-5
    weight_decay: float = 0.0
    kwargs: dict[str, Any] = field(default_factory=dict)
