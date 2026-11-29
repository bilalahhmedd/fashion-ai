import time
import torch

def train_one_epoch(model,train_loader,optimizer,criterion,device):

    model.train()
    model.backbone.eval()

    running_loss = 0.0
    total_samples = 0

    for batch in train_loader:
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

    return running_loss / total_samples if total_samples > 0 else 0.0


def train_model(
        model,
        train_loader,
        val_loader,
        optimizer,
        criterion,
        device,
        epochs=2,
        checkpoint_path = "checkpoints/best_model.pth"
    ):

    best_val_loss = float("inf")
    for epoch in range(epochs):
        start_time = time.time()

        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )

        val_results = validate(model, val_loader, criterion, device)
        val_loss = sum(metrics["loss"] for metrics in val_results.values())

        elapsed_time = time.time() - start_time

        for task, metrics in val_results.items():
            print(
                f"{task}: "
                f"Loss={metrics['loss']:.4f}, "
                f"Accuracy={metrics['accuracy']:.4f}"
            )
            print(f"Time: {elapsed_time:.2f}s")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "epoch": epoch+1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss
            }, 
                       
                       checkpoint_path)
            print(f"Saved best model with validation loss: {best_val_loss:.4f}")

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

        for batch in val_loader:

            images = batch["image"].to(device)

            labels = {
                task: batch[task].to(device)
                for task in criterion
            }

            outputs = model(images)

            batch_size = images.size(0)
            total_samples += batch_size

            for task in criterion:

                loss = criterion[task](
                    outputs[task],
                    labels[task]
                )

                total_losses[task] += loss.item() * batch_size

                predictions = outputs[task].argmax(dim=1)

                correct[task] += (
                    predictions == labels[task]
                ).sum().item()

    results = {}

    for task in criterion:

        results[task] = {
            "loss": total_losses[task] / total_samples,
            "accuracy": correct[task] / total_samples
        }

    return results