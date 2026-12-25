import json
from pathlib import Path
import sys
import pathlib

import torch

from src.models.multitask_resnet import MultiTaskResNet


# ============================================================
# Project Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "experiments"
    / "full_data_baseline"
    / "checkpoints"
    / "best_model.pth"
)

LABEL_MAPS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "label_maps.json"
)


# ============================================================
# Fashion Model Loader
# ============================================================

class FashionModelLoader:

    def __init__(
        self,
        checkpoint_path=CHECKPOINT_PATH,
        label_maps_path=LABEL_MAPS_PATH
    ):

        self.device = torch.device("cpu")

        self.checkpoint_path = Path(checkpoint_path)
        self.label_maps_path = Path(label_maps_path)

        # Validate file paths
        self._validate_paths()

        # Load class mappings
        self.label_maps = self._load_label_maps()

        # Build model architecture
        self.model = self._build_model()

        # Load trained weights
        self.checkpoint_info = self._load_checkpoint()

        # Prepare model for inference
        self.model.to(self.device)
        self.model.eval()

    # --------------------------------------------------------
    # Validate Paths
    # --------------------------------------------------------

    def _validate_paths(self):

        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Model checkpoint not found: {self.checkpoint_path}"
            )

        if not self.label_maps_path.is_file():
            raise FileNotFoundError(
                f"Label mappings not found: {self.label_maps_path}"
            )

    # --------------------------------------------------------
    # Load Label Mappings
    # --------------------------------------------------------

    def _load_label_maps(self):

        with open(self.label_maps_path, "r", encoding="utf-8") as file:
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

            if not isinstance(mapping, dict) or not mapping:
                raise ValueError(
                    f"Invalid label mapping for {task}"
                )

            indices = list(mapping.values())

            if not all(
                isinstance(index, int) and not isinstance(index, bool)
                for index in indices
            ):
                raise ValueError(
                    f"Class indices must be integers for {task}"
                )

            if sorted(indices) != list(range(len(mapping))):
                raise ValueError(
                    f"Class indices must be contiguous and start at 0: {task}"
                )

        return label_maps

    # --------------------------------------------------------
    # Build Model Architecture
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Load Trained Checkpoint
    # --------------------------------------------------------

    def _load_checkpoint(self):
        # Compatibility with checkpoints serialized using newer pathlib
        sys.modules["pathlib._local"] = pathlib

        checkpoint = torch.load(
            self.checkpoint_path,
            map_location=self.device,
            weights_only=False
        )

        if not isinstance(checkpoint, dict):
            raise ValueError("Invalid checkpoint format.")

        if "model_state_dict" not in checkpoint:
            raise ValueError(
                "Checkpoint does not contain model_state_dict."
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

        return {
            "epoch": checkpoint.get("epoch"),
            "best_val_loss": checkpoint.get("best_val_loss"),
            "global_step": checkpoint.get("global_step")
        }