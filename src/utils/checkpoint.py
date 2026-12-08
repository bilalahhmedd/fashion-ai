import os
import random
from pathlib import Path

import numpy as np
import torch


def save_checkpoint(
    path,
    model,
    optimizer,
    epoch,
    best_val_loss,
    config,
    scheduler=None,
    global_step=0
):
    checkpoint = {
        "epoch": epoch,
        "global_step": global_step,
        "best_val_loss": best_val_loss,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": config,
        "python_random_state": random.getstate(),
        "numpy_random_state": np.random.get_state(),
        "torch_random_state": torch.get_rng_state()
    }

    if scheduler is not None:
        checkpoint["scheduler_state_dict"] = scheduler.state_dict()

    if torch.cuda.is_available():
        checkpoint["cuda_random_state"] = torch.cuda.get_rng_state_all()

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Save to a temporary file first
    temp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, temp_path)

    # Replace the previous checkpoint atomically
    os.replace(temp_path, path)


def load_checkpoint(
    path,
    model,
    optimizer,
    device,
    scheduler=None
):
    # Only load checkpoints that you trust.
    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if scheduler is not None and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    # Restore Python, NumPy and CPU PyTorch RNG states
    random.setstate(checkpoint["python_random_state"])
    np.random.set_state(checkpoint["numpy_random_state"])

    torch.set_rng_state(
        checkpoint["torch_random_state"].cpu()
    )

    # Restore CUDA RNG states
    if (
        device.type == "cuda"
        and torch.cuda.is_available()
        and "cuda_random_state" in checkpoint
    ):
        torch.cuda.set_rng_state_all(
            [state.cpu() for state in checkpoint["cuda_random_state"]]
        )

    return {
        "epoch": checkpoint["epoch"],
        "global_step": checkpoint["global_step"],
        "best_val_loss": checkpoint["best_val_loss"]
    }