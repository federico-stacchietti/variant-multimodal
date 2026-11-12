import torch
from torch.types import Device
from torch.utils.data import DataLoader
from transformers import PreTrainedModel, PreTrainedTokenizerBase
from pathlib import Path

from variant_multimodal.training.checkpoints import save_checkpoint
from variant_multimodal.training.configs.run_base import RunConfig


def move_batch_to_device(batch: dict, device: Device) -> dict:
    return {
        key: value.to(device) if hasattr(value, "to") else value
        for key, value in batch.items()
    }


def train_one_epoch(
    model: PreTrainedModel,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: Device,
) -> float:
    model.train()
    total_loss = 0.0

    for batch_idx, batch in enumerate(train_loader, start=1):
        batch = move_batch_to_device(batch, device)
        outputs = model(**batch)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item()
        if batch_idx % 10 == 0:
            print(f"Batch: {batch_idx}/{len(train_loader)} loss={loss.item():.4f}")

    return total_loss / max(len(train_loader), 1)


def evaluate(
    model: PreTrainedModel,
    val_loader: DataLoader | None,
    device: Device,
) -> float | None:
    if val_loader is None:
        return None

    model.eval()
    total_loss = 0.0
    with torch.inference_mode():
        for batch in val_loader:
            batch = move_batch_to_device(batch, device)
            outputs = model(**batch)
            total_loss += outputs.loss.item()

    return total_loss / max(len(val_loader), 1)


def build_optimizer(
    model: PreTrainedModel,
    config: RunConfig,
) -> torch.optim.Optimizer:
    if config.optimizer.optimizer_name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=config.optimizer.learning_rate,
            weight_decay=config.optimizer.weight_decay,
            **config.optimizer.kwargs,
        )
    else:
        raise ValueError(f"Unknown optimizer: {config.optimizer.optimizer_name}")


def train(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    config: RunConfig,
    device: Device,
    run_folder: Path,
) -> dict:
    optimizer = build_optimizer(model=model, config=config)

    history = []
    for epoch in range(1, config.training_loop.num_epochs + 1):
        print(f"Epoch {epoch}/{config.training_loop.num_epochs}")
        train_loss = train_one_epoch(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            device=device,
        )
        val_loss = evaluate(model=model, val_loader=val_loader, device=device)
        metrics = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
        }
        history.append(metrics)
        print(f"train_loss={train_loss:.4f}")
        if val_loss is not None:
            print(f"val_loss={val_loss:.4f}")

        checkpoint_folder = save_checkpoint(
            run_folder=run_folder,
            model=model,
            tokenizer=tokenizer,
            optimizer=optimizer,
            epoch=epoch,
            metrics=metrics,
        )
        print(f"Saved checkpoint: {checkpoint_folder}")

    return {"history": history}
