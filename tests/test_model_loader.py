from src.inference.model_loader import FashionModelLoader


def main():

    loader = FashionModelLoader()

    print("\n========== MODEL INFORMATION ==========")

    print("Device:", loader.device)
    print("Checkpoint:", loader.checkpoint_path)
    print("Label maps:", loader.label_maps_path)

    print("Evaluation mode:", not loader.model.training)

    print("\n========== CLASSIFICATION HEADS ==========")

    for task, mapping in loader.label_maps.items():
        print(f"{task}: {len(mapping)} classes")

    print("\n========== CHECKPOINT INFORMATION ==========")

    print(loader.checkpoint_info)


if __name__ == "__main__":
    main()