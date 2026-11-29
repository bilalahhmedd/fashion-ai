import pandas as pd
import torch

from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset


class FashionDataset(Dataset):

    def __init__(self, csv_file, image_root, label_maps, transform=None):

        self.data = pd.read_csv(csv_file)
        self.image_root = Path(image_root).resolve()
        self.label_maps = label_maps
        self.transform = transform

        self.target_columns = [
            "articleType",
            "baseColour",
            "gender"
        ]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        image_filename = Path(row["image_path"]).name
        image_path = self.image_root / image_filename

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        labels = {
            col: self.label_maps[col][row[col]]
            for col in self.target_columns
        }

        return {
            "image": image,
            "articleType": torch.tensor(labels["articleType"], dtype=torch.long),
            "baseColour": torch.tensor(labels["baseColour"], dtype=torch.long),
            "gender": torch.tensor(labels["gender"], dtype=torch.long)
        }