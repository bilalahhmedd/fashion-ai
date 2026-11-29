from src.models.multitask_resnet import MultiTaskResNet


def build_model(config, label_maps):

    model_config = config["model"]

    if model_config["architecture"] != "resnet50":
        raise ValueError(
            f"Unsupported architecture: {model_config['architecture']}"
        )

    model = MultiTaskResNet(
        num_article_types=len(label_maps["articleType"]),
        num_colours=len(label_maps["baseColour"]),
        num_genders=len(label_maps["gender"]),
        pretrained=model_config["pretrained"],
        freeze_backbone=model_config["freeze_backbone"]
    )

    return model