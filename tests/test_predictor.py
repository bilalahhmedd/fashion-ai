from pprint import pprint

from src.inference.model_loader import FashionModelLoader
from src.inference.preprocessor import FashionImagePreprocessor
from src.inference.predictor import FashionPredictor


def main():

    # Load trained model
    model_loader = FashionModelLoader()

    # Initialize preprocessor
    preprocessor = FashionImagePreprocessor()

    # Initialize predictor
    predictor = FashionPredictor(
        model_loader=model_loader,
        preprocessor=preprocessor
    )

    # Test image
    image_path = (
        "data/raw/images/1163.jpg"
    )

    # Generate predictions
    predictions = predictor.predict(image_path)

    print("\n========== FASHION AI PREDICTIONS ==========")

    pprint(predictions)

    print("\n========== FORMATTED RESULTS ==========")

    for task, result in predictions.items():

        print(
            f"{task}: {result['label']} "
            f"({result['confidence'] * 100:.2f}%)"
        )


if __name__ == "__main__":
    main()