import random
import numpy as np
import torch

from torch.utils.data import DataLoader

from src.datasets.fashion_dataset import FashionDataset
from src.datasets.transforms import build_transforms


def seed_worker(worker_id):
    """
    Initialize random seeds for each DataLoader worker.
    """

    worker_seed = torch.initial_seed() % (2**32)

    np.random.seed(worker_seed)
    random.seed(worker_seed)


def create_dataloaders(
    train_csv,
    val_csv,
    test_csv,
    image_root,
    label_maps,
    image_size=224,
    batch_size=32,
    num_workers=2,
    seed=42
):

    train_transform, eval_transform = build_transforms(
        image_size=image_size
    )

    train_dataset = FashionDataset(
        train_csv,
        image_root,
        label_maps,
        train_transform
    )

    val_dataset = FashionDataset(
        val_csv,
        image_root,
        label_maps,
        eval_transform
    )

    test_dataset = FashionDataset(
        test_csv,
        image_root,
        label_maps,
        eval_transform
    )

    # Dedicated random generator for reproducible sampling
    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        worker_init_fn=seed_worker,
        generator=generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        worker_init_fn=seed_worker
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        worker_init_fn=seed_worker
    )

    return train_loader, val_loader, test_loader
