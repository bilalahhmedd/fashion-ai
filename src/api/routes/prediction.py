from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from PIL import Image, UnidentifiedImageError

from src.api.schemas import PredictionResponse


router = APIRouter()

MAX_IMAGE_SIZE = 10 * 1024 * 1024  # 10 MB

SUPPORTED_FORMATS = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp"
}


@router.post(
    "/predict",
    response_model=PredictionResponse
)
def predict_image(
    request: Request,
    file: UploadFile = File(...)
):

    image_bytes = file.file.read(MAX_IMAGE_SIZE + 1)

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty."
        )

    if len(image_bytes) > MAX_IMAGE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image size exceeds the 10 MB limit."
        )

    # Validate actual image content, not just filename or MIME type.
    try:
        with Image.open(BytesIO(image_bytes)) as image:
            image_format = image.format

            if image_format not in SUPPORTED_FORMATS:
                raise HTTPException(
                    status_code=415,
                    detail="Only JPEG, PNG and WEBP images are supported."
                )

            image.verify()

    except HTTPException:
        raise

    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is not a valid image."
        )

    predictor = request.app.state.predictor

    # Existing predictor accepts an image path.
    # Use a temporary file and remove it after inference.
    temp_path = None

    try:
        with NamedTemporaryFile(
            suffix=SUPPORTED_FORMATS[image_format],
            delete=False
        ) as temp_file:

            temp_file.write(image_bytes)
            temp_path = Path(temp_file.name)

        predictions = predictor.predict(temp_path)

        return PredictionResponse(
            success=True,
            predictions=predictions
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="An error occurred during image prediction."
        )

    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)