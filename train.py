import argparse
import json
import random
import numpy as np
import torch
import torch.nn as nn

from src.utils.config import load_config
from src.datasets.data_loader import create_dataloaders
from src.models.build_model import build_model
from src.training.train import train_model


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():

    # -----------------------------------------
    # 1. Command-line arguments
    # -----------------------------------------

    parser = argparse.ArgumentParser(
        description="Fashion AI Multi-task Training"
    )

    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to configuration YAML file"
    )

    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Checkpoint path for resuming training"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Initialize components without starting training"
    )

    args = parser.parse_args()

    # -----------------------------------------
    # 2. Load configuration
    # -----------------------------------------

    config = load_config(args.config)

    print("\nConfiguration loaded successfully.")

    # -----------------------------------------
    # 3. Set random seed
    # -----------------------------------------

    seed = config["project"]["seed"]
    set_seed(seed)

    print(f"Random seed: {seed}")

    # -----------------------------------------
    # 4. Initialize device
    # -----------------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    # -----------------------------------------
    # 5. Load label mappings
    # -----------------------------------------

    with open(config["data"]["label_maps"], "r") as file:
        label_maps = json.load(file)

    print("Label mappings loaded.")

    # -----------------------------------------
    # 6. Initialize DataLoaders
    # -----------------------------------------

    data_config = config["data"]

    train_loader, val_loader, test_loader = create_dataloaders(
        train_csv=data_config["train_csv"],
        val_csv=data_config["val_csv"],
        test_csv=data_config["test_csv"],
        image_root=data_config["image_root"],
        label_maps=label_maps,
        image_size=data_config["image_size"],
        batch_size=data_config["batch_size"],
        num_workers=data_config["num_workers"],
        seed=config["project"]["seed"]
    )

    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")

    # -----------------------------------------
    # 7. Build model
    # -----------------------------------------

    model = build_model(config, label_maps)

    model = model.to(device)

    print("\nModel initialized:")
    print(config["model"]["architecture"])

    # -----------------------------------------
    # 8. Initialize loss functions
    # -----------------------------------------

    training_config = config["training"]

    if training_config["loss"] != "cross_entropy":
        raise ValueError(
            f"Unsupported loss: {training_config['loss']}"
        )

    criterion = {
        "articleType": nn.CrossEntropyLoss(),
        "baseColour": nn.CrossEntropyLoss(),
        "gender": nn.CrossEntropyLoss()
    }

    # -----------------------------------------
    # 9. Initialize optimizer
    # -----------------------------------------

    optimizer = torch.optim.AdamW(
        filter(
            lambda parameter: parameter.requires_grad,
            model.parameters()
        ),
        lr=training_config["learning_rate"],
        weight_decay=training_config["weight_decay"]
    )

    # -----------------------------------------
    # 10. Start training
    # -----------------------------------------

    checkpoint_config = config["checkpoint"]
    
    if args.dry_run:
        print("\nDry run successful. Training was not started.")
        return
    
    print("\nStarting training...")

    train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        epochs=training_config["epochs"],
        checkpoint_dir=checkpoint_config["directory"],
        best_checkpoint_name=checkpoint_config["best_model"],
        latest_checkpoint_name=checkpoint_config["latest_model"],
        resume_from=args.resume,
        config=config
    )

    print("\nTraining process completed.")


if __name__ == "__main__":
    main()