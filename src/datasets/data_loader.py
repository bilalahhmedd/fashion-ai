from torch.utils.data import DataLoader

from src.datasets.fashion_dataset import FashionDataset
from src.datasets.transforms import build_transforms


def create_dataloaders(
    train_csv,
    val_csv,
    test_csv,
    image_root,
    label_maps,
    image_size=224,
    batch_size=32,
    num_workers=2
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

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return train_loader, val_loader, test_loader