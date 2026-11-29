import torch
import numpy as np

from sklearn.metrics import(
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

def evaluate_model(
        model,
        data_loader,
        device,
        label_maps
):
    model.eval()

    all_predictions = {
        "articleType": [],
        "baseColour": [],
        "gender": []
    }

    all_targets = {
        "articleType": [],
        "baseColour": [],
        "gender": []
    }

    with torch.no_grad():
        for batch in data_loader:
            images = batch["image"].to(device)
            outputs = model(images)

            for task in all_predictions:
                predictions = outputs[task].argmax(dim=1).cpu().numpy()
                all_predictions[task].extend(predictions)
                all_targets[task].extend(batch[task].cpu().numpy())

    results = {}
    for task in all_predictions:
        predictions = np.array(all_predictions[task])
        targets = np.array(all_targets[task])
        results[task] = {
            "accuracy": accuracy_score(targets, predictions),
            "macro_precision": precision_score(
                targets, predictions, average="macro", zero_division=0
            ),
            "macro_recall": recall_score(
                targets, predictions, average="macro", zero_division=0
            ),
            "macro_f1": f1_score(
                targets, predictions, average="macro", zero_division=0
            ),
            "weighted_f1": f1_score(
                targets, predictions, average="weighted", zero_division=0
            )
        }
        # Convert integer IDs into original class names
        label_names = sorted(
            label_maps[task],
            key=label_maps[task].get
        )

        results[task]["classification_report"] = classification_report(
            targets,
            predictions,
            labels=list(range(len(label_names))),
            target_names=label_names,
            zero_division=0
        )
    results["_predictions"] = all_predictions
    results["_targets"] = all_targets
    return results