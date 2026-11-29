import torch
import torch.nn as nn
from torchvision import models


class MultiTaskResNet(nn.Module):

    def __init__(
        self,
        num_article_types=54,
        num_colours=35,
        num_genders=5,
        pretrained=True
    ):

        super().__init__()

        # Load pretrained ResNet-50
        weights = (
            models.ResNet50_Weights.DEFAULT
            if pretrained else None
        )

        backbone = models.resnet50(weights=weights)

        # Remove original ImageNet classification layer
        self.backbone = nn.Sequential(
            *list(backbone.children())[:-1]
        )
        # Freeze pretrained backbone
        for param in self.backbone.parameters():
            param.requires_grad = False

        # Shared feature representation: 2048 dimensions
        self.article_head = nn.Linear(
            2048, num_article_types
        )

        self.colour_head = nn.Linear(
            2048, num_colours
        )

        self.gender_head = nn.Linear(
            2048, num_genders
        )

    def forward(self, x):

        features = self.backbone(x)

        features = torch.flatten(features, 1)

        article_logits = self.article_head(features)
        colour_logits = self.colour_head(features)
        gender_logits = self.gender_head(features)

        return {
            "articleType": article_logits,
            "baseColour": colour_logits,
            "gender": gender_logits
        }