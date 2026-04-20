from typing import cast
from unittest.mock import Mock

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from variant_multimodal.training.checkpoints import save_checkpoint


def test_save_checkpoint_retries_without_safe_serialization_for_shared_tensor_error(
    tmp_path,
):
    model = Mock()
    model.save_pretrained.side_effect = [
        RuntimeError("The weights trying to be saved contained shared tensors"),
        None,
    ]
    tokenizer = Mock()
    optimizer = Mock()
    optimizer.state_dict.return_value = {"optimizer_state": "dummy"}

    checkpoint_folder = save_checkpoint(
        run_folder=tmp_path,
        model=cast(PreTrainedModel, model),
        tokenizer=cast(PreTrainedTokenizerBase, tokenizer),
        optimizer=cast(torch.optim.Optimizer, optimizer),
        epoch=1,
        metrics={"train_loss": 1.23},
    )

    assert checkpoint_folder == tmp_path / "checkpoint-epoch-1"

    assert model.save_pretrained.call_count == 2
    model.save_pretrained.assert_any_call(checkpoint_folder)
    model.save_pretrained.assert_any_call(
        checkpoint_folder,
        safe_serialization=False,
    )

    tokenizer.save_pretrained.assert_called_once_with(checkpoint_folder)
    optimizer.state_dict.assert_called_once()

    training_state_path = checkpoint_folder / "training_state.pt"
    assert training_state_path.exists()

    training_state = torch.load(training_state_path)
    assert training_state == {
        "optimizer": {"optimizer_state": "dummy"},
        "epoch": 1,
        "metrics": {"train_loss": 1.23},
    }
