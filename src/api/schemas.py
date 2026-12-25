from pydantic import BaseModel


class AttributePrediction(BaseModel):
    label: str
    class_index: int
    confidence: float


class FashionPredictions(BaseModel):
    articleType: AttributePrediction
    baseColour: AttributePrediction
    gender: AttributePrediction


class PredictionResponse(BaseModel):
    success: bool
    predictions: FashionPredictions


class HealthResponse(BaseModel):
    status: str