from io import BytesIO
from pathlib import Path

from PIL import Image, UnidentifiedImageError
from torchvision import transforms


MAX_IMAGE_PIXELS = 20_000_000

SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP"}


class InvalidImageError(ValueError):
    pass


class UnsupportedImageFormatError(ValueError):
    pass


class ImageTooLargeError(ValueError):
    pass


class FashionImagePreprocessor:

    def __init__(self, image_size=224):

        self.image_size = image_size

        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def preprocess_bytes(self, image_bytes):

        try:
            with Image.open(BytesIO(image_bytes)) as image:

                if image.format not in SUPPORTED_FORMATS:
                    raise UnsupportedImageFormatError(
                        "Only JPEG, PNG and WEBP images are supported."
                    )

                width, height = image.size

                if width <= 0 or height <= 0:
                    raise InvalidImageError("Invalid image dimensions.")

                if width * height > MAX_IMAGE_PIXELS:
                    raise ImageTooLargeError(
                        "Image dimensions exceed the 20-megapixel limit."
                    )

                image.load()
                image = image.convert("RGB")

                return self.transform(image).unsqueeze(0)

        except (
            UnidentifiedImageError,
            OSError,
            Image.DecompressionBombError
        ) as error:

            raise InvalidImageError(
                "Uploaded file is not a valid or readable image."
            ) from error

    def preprocess(self, image_path):

        image_path = Path(image_path)

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        with open(image_path, "rb") as file:
            image_bytes = file.read()

        return self.preprocess_bytes(image_bytes)