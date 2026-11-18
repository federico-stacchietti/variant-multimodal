from dataclasses import dataclass, field


@dataclass
class MetricsConfig:
    metrics: list[str] = field(
        default_factory=lambda: ["accuracy", "average_precision", "roc_auc"]
    )
