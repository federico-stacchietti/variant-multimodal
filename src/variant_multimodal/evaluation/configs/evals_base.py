from dataclasses import dataclass, field

from variant_multimodal.evaluation.configs.sub_configs.metrics_base import MetricsConfig


@dataclass
class EvalConfig:
    metric_config: MetricsConfig = field(default_factory=MetricsConfig)
