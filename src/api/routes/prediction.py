import logging

from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from src.api.schemas import PredictionResponse
from src.inference.preprocessor import (
    InvalidImageError,
    UnsupportedImageFormatError,
    ImageTooLargeError
)


logger = logging.getLogger(__name__)

router = APIRouter()

MAX_IMAGE_SIZE = 10 * 1024 * 1024  # 10 MB


@router.post(
    "/predict",
    response_model=PredictionResponse
)
def predict_image(
    request: Request,
    file: UploadFile = File(...)
):

    try:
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

        predictor = request.app.state.predictor

        predictions = predictor.predict_bytes(image_bytes)

        return PredictionResponse(
            success=True,
            predictions=predictions
        )

    except HTTPException:
        raise

    except UnsupportedImageFormatError as error:
        raise HTTPException(
            status_code=415,
            detail=str(error)
        )

    except ImageTooLargeError as error:
        raise HTTPException(
            status_code=413,
            detail=str(error)
        )

    except InvalidImageError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception:
        logger.exception("Fashion image prediction failed.")

        raise HTTPException(
            status_code=500,
            detail="Internal prediction error."
        )