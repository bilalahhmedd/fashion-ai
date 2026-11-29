from pathlib import Path
import yaml


def load_config(config_path):
    """
    Load YAML configuration and resolve project paths.
    """

    config_path = Path(config_path).resolve()

    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}"
        )

    project_root = config_path.parent.parent

    with open(config_path, "r") as file:
        config = yaml.safe_load(file)

    # Resolve data paths relative to project root
    data_path_keys = [
        "train_csv",
        "val_csv",
        "test_csv",
        "label_maps",
        "image_root"
    ]

    for key in data_path_keys:
        config["data"][key] = (
            project_root / config["data"][key]
        ).resolve()

    # Resolve checkpoint directory
    config["checkpoint"]["directory"] = (
        project_root / config["checkpoint"]["directory"]
    ).resolve()

    return config