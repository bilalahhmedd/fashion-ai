import torch
import torch.nn.functional as F

from src.inference.preprocessor import FashionImagePreprocessor


class FashionPredictor:

    def __init__(self, model_loader, preprocessor=None):

        self.model_loader = model_loader
        self.model = model_loader.model
        self.device = model_loader.device
        self.label_maps = model_loader.label_maps

        self.preprocessor = (
            preprocessor
            if preprocessor is not None
            else FashionImagePreprocessor()
        )

        # Convert label mappings:
        # {"Shirts": 37} -> {37: "Shirts"}
        self.index_to_label = {
            task: {
                index: label
                for label, index in mapping.items()
            }
            for task, mapping in self.label_maps.items()
        }

    def predict(self, image_path):

        # Step 1: Preprocess image
        image_tensor = self.preprocessor.preprocess(image_path)
        image_tensor = image_tensor.to(self.device)

        # Step 2: Model inference
        with torch.inference_mode():

            outputs = self.model(image_tensor)

        # Step 3: Post-process predictions
        predictions = {}

        for task, logits in outputs.items():

            if task not in self.index_to_label:
                raise ValueError(
                    f"Unexpected model output: {task}"
                )

            probabilities = F.softmax(logits, dim=1)

            confidence, predicted_index = torch.max(
                probabilities,
                dim=1
            )

            predicted_index = predicted_index.item()
            confidence = confidence.item()

            predicted_label = self.index_to_label[task].get(
                predicted_index
            )

            if predicted_label is None:
                raise ValueError(
                    f"Unknown class index {predicted_index} "
                    f"for task {task}"
                )

            predictions[task] = {
                "label": predicted_label,
                "class_index": predicted_index,
                "confidence": confidence
            }

        return predictions