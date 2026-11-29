import torch
import torch.nn as nn
from torchvision import models


class MultiTaskResNet(nn.Module):

    def __init__(
        self,
        num_article_types=54,
        num_colours=35,
        num_genders=5,
        pretrained=True,
        freeze_backbone=True
    ):
        super().__init__()

        weights = (
            models.ResNet50_Weights.DEFAULT
            if pretrained else None
        )

        backbone = models.resnet50(weights=weights)

        self.backbone = nn.Sequential(
            *list(backbone.children())[:-1]
        )

        self.article_head = nn.Linear(2048, num_article_types)
        self.colour_head = nn.Linear(2048, num_colours)
        self.gender_head = nn.Linear(2048, num_genders)

        self.freeze_backbone = freeze_backbone

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

    def forward(self, x):

        features = self.backbone(x)
        features = torch.flatten(features, 1)

        return {
            "articleType": self.article_head(features),
            "baseColour": self.colour_head(features),
            "gender": self.gender_head(features)
        }