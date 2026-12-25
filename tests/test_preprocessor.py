from src.inference.preprocessor import FashionImagePreprocessor


def main():

    preprocessor = FashionImagePreprocessor()

    image_path = (
        "data/raw/images"
    )

    # Replace this with an actual image filename
    image_path += "/1163.jpg"

    image_tensor = preprocessor.preprocess(image_path)

    print("Image tensor shape:", image_tensor.shape)
    print("Tensor data type:", image_tensor.dtype)
    print("Minimum value:", image_tensor.min().item())
    print("Maximum value:", image_tensor.max().item())


if __name__ == "__main__":
    main()