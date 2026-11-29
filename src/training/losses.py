import torch
import torch.nn as nn
import pandas as pd


def calculate_class_weights(csv_path, label_maps, beta=0.999):
    df = pd.read_csv(csv_path)
    weights = {}

    for task,mapping in label_maps.items():
        counts = (
            df[task]
            .map(mapping)
            .value_counts()
            .reindex(range(len(mapping)),fill_value=0)
            .sort_index()
        )
        counts = torch.tensor(counts.values, dtype=torch.float32)
        effective_num = 1.0 - torch.pow(beta, counts)
        class_weights = (1.0 - beta) / effective_num
        class_weights = class_weights / class_weights.mean()
        weights[task] = class_weights

    return weights