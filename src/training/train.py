import time
import torch
from tqdm.auto import tqdm

from src.utils.checkpoint import (
    save_checkpoint,
    load_checkpoint
)


def train_one_epoch(model, train_loader, optimizer, criterion, device):

    model.train()
    model.backbone.eval()

    running_loss = 0.0
    total_samples = 0

    progress_bar = tqdm(
        train_loader,
        desc="Training",
        leave=True
    )

    for batch in progress_bar:

        images = batch["image"].to(device)

        labels = {
            task: batch[task].to(device)
            for task in criterion
        }

        outputs = model(images)

        losses = {
            task: criterion[task](outputs[task], labels[task])
            for task in criterion
        }

        total_loss = sum(losses.values())

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        batch_size = images.size(0)

        running_loss += total_loss.item() * batch_size
        total_samples += batch_size

        progress_bar.set_postfix(
            loss=f"{total_loss.item():.4f}"
        )

    return running_loss / total_samples if total_samples > 0 else 0.0


def train_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    criterion,
    device,
    epochs=2,
    checkpoint_dir="checkpoints",
    best_checkpoint_name="best_model.pth",
    latest_checkpoint_name="latest_model.pth",
    resume_from=None,
    scheduler=None,
    config=None
):

    best_checkpoint_path = (
        f"{checkpoint_dir}/{best_checkpoint_name}"
    )

    latest_checkpoint_path = (
        f"{checkpoint_dir}/{latest_checkpoint_name}"
    )

    start_epoch = 0
    best_val_loss = float("inf")
    global_step = 0

    # Resume training if a checkpoint is provided
    if resume_from is not None:

        state = load_checkpoint(
            resume_from,
            model,
            optimizer,
            device,
            scheduler
        )
        global_step = state["global_step"]
        start_epoch = state["epoch"]
        best_val_loss = state["best_val_loss"]

        print(f"Resuming from epoch {start_epoch + 1}")
        print(f"Previous best validation loss: {best_val_loss:.4f}")

    for epoch in range(start_epoch, epochs):

        start_time = time.time()

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device
        )
        global_step += len(train_loader)
        val_results = validate(
            model,
            val_loader,
            criterion,
            device
        )

        val_loss = sum(
            metrics["loss"]
            for metrics in val_results.values()
        )

        # Update scheduler
        if scheduler is not None:
            if isinstance(
                scheduler,
                torch.optim.lr_scheduler.ReduceLROnPlateau
            ):
                scheduler.step(val_loss)
            else:
                scheduler.step()

        elapsed_time = time.time() - start_time

        print(f"\nEpoch {epoch + 1}/{epochs}")
        print(f"Training Loss: {train_loss:.4f}")
        print(f"Validation Loss: {val_loss:.4f}")

        for task, metrics in val_results.items():

            print(
                f"{task}: "
                f"Loss={metrics['loss']:.4f}, "
                f"Accuracy={metrics['accuracy']:.4f}"
            )

        print(f"Time: {elapsed_time:.2f}s")

        # Save best checkpoint only when validation improves
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            save_checkpoint(
                best_checkpoint_path,
                model,
                optimizer,
                epoch + 1,
                best_val_loss,
                config or {},
                scheduler,
                global_step=global_step
            )

            print(
                f"Saved best checkpoint. "
                f"Validation loss: {best_val_loss:.4f}"
            )

        # Save latest checkpoint after every completed epoch
        save_checkpoint(
            latest_checkpoint_path,
            model,
            optimizer,
            epoch + 1,
            best_val_loss,
            config or {},
            scheduler,
            global_step=global_step
        )

        print("Latest checkpoint saved.")



def validate(model, val_loader, criterion, device):

    model.eval()

    total_losses = {
        task: 0.0 for task in criterion
    }

    correct = {
        task: 0 for task in criterion
    }

    total_samples = 0

    with torch.no_grad():

        progress_bar = tqdm(
            val_loader,
            desc="Validation",
            leave=True
        )

        for batch in progress_bar:

            images = batch["image"].to(device)

            labels = {
                task: batch[task].to(device)
                for task in criterion
            }

            outputs = model(images)

            batch_size = images.size(0)
            total_samples += batch_size

            batch_losses = {}

            for task in criterion:

                loss = criterion[task](
                    outputs[task],
                    labels[task]
                )

                batch_losses[task] = loss.item()

                total_losses[task] += loss.item() * batch_size

                predictions = outputs[task].argmax(dim=1)

                correct[task] += (
                    predictions == labels[task]
                ).sum().item()

            progress_bar.set_postfix(
                loss=f"{sum(batch_losses.values()):.4f}"
            )

    if total_samples == 0:
        raise ValueError("Validation DataLoader is empty.")

    results = {}

    for task in criterion:

        results[task] = {
            "loss": total_losses[task] / total_samples,
            "accuracy": correct[task] / total_samples
        }

    return results

