import json
from pathlib import Path

import torch

from src.models.multitask_resnet import MultiTaskResNet


class FashionModelLoader:

    def __init__(self, checkpoint_path, label_maps_path):

        self.device = torch.device("cpu")

        self.checkpoint_path = Path(checkpoint_path)
        self.label_maps_path = Path(label_maps_path)

        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {self.checkpoint_path}"
            )

        if not self.label_maps_path.exists():
            raise FileNotFoundError(
                f"Label maps not found: {self.label_maps_path}"
            )

        self.label_maps = self._load_label_maps()

        self.model = self._build_model()

        self._load_checkpoint()

        self.model.to(self.device)
        self.model.eval()

    def _load_label_maps(self):

        with open(self.label_maps_path, "r") as file:
            label_maps = json.load(file)

        required_tasks = [
            "articleType",
            "baseColour",
            "gender"
        ]

        for task in required_tasks:

            if task not in label_maps:
                raise ValueError(
                    f"Missing label mapping: {task}"
                )

            mapping = label_maps[task]

            indices = sorted(mapping.values())

            if indices != list(range(len(mapping))):
                raise ValueError(
                    f"Invalid class indices for {task}"
                )

        return label_maps

    def _build_model(self):

        return MultiTaskResNet(
            num_article_types=len(
                self.label_maps["articleType"]
            ),
            num_colours=len(
                self.label_maps["baseColour"]
            ),
            num_genders=len(
                self.label_maps["gender"]
            ),
            pretrained=False,
            freeze_backbone=False
        )

    def _load_checkpoint(self):

        checkpoint = torch.load(
            self.checkpoint_path,
            map_location=self.device,
            weights_only=False
        )

        if "model_state_dict" not in checkpoint:
            raise ValueError(
                "Invalid checkpoint format."
            )

        self.model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True
        )

        print("Model checkpoint loaded successfully.")

        if "epoch" in checkpoint:
            print(f"Training epoch: {checkpoint['epoch']}")

        if "best_val_loss" in checkpoint:
            print(
                f"Best validation loss: "
                f"{checkpoint['best_val_loss']:.4f}"
            )