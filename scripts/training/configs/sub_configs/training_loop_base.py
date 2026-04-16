from dataclasses import dataclass
from pathlib import Path

@dataclass
class TrainingLoopConfig:
    checkpoint_path: Path | None = None
    batch_size: int = 32
    num_epochs: int = 5
    validation_split: float = 0.1
    mlm_probability: float = 0.15
    max_length: int | None = None
    num_workers: int = 0
    seed: int = 42
    local_files_only: bool = False
    output_folder: Path = Path(__file__).resolve().parents[2] / "artifacts"
        
