from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.api.routes.prediction import router as prediction_router
from src.inference.model_loader import FashionModelLoader
from src.inference.preprocessor import FashionImagePreprocessor
from src.inference.predictor import FashionPredictor


@asynccontextmanager
async def lifespan(app: FastAPI):

    # Load model once during application startup.
    model_loader = FashionModelLoader()

    preprocessor = FashionImagePreprocessor()

    predictor = FashionPredictor(
        model_loader=model_loader,
        preprocessor=preprocessor
    )

    app.state.predictor = predictor

    print("Fashion AI inference engine initialized.")

    yield

    print("Fashion AI API shutting down.")


app = FastAPI(
    title="Fashion AI API",
    description=(
        "Multi-task fashion image classification "
        "using ResNet50."
    ),
    version="1.0.0",
    lifespan=lifespan
)


app.include_router(prediction_router)


@app.get("/")
def root():

    return {
        "message": "Fashion AI API is running",
        "version": "1.0.0"
    }


@app.get("/health")
def health():

    return {
        "status": "healthy"
    }