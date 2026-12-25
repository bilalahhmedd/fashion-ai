from fastapi import FastAPI

app = FastAPI(
    title="Fashion AI API",
    description=(
        "Multi-task fashion image classification "
        "using ResNet50."
    ),
    version="1.0.0"
)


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