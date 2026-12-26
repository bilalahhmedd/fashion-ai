# Fashion AI

A multi-task fashion image classification project built with PyTorch and ResNet50.

The model takes a fashion product image and predicts three attributes:

- Article type (54 classes)
- Base colour (35 classes)
- Gender (5 classes)

## Model Architecture

The model uses an ImageNet-pretrained ResNet50 as a shared feature extractor, followed by three independent classification heads.

```text
                 Input Image
                      |
                  ResNet50
                      |
               Feature Vector
                      |
          +-----------+-----------+
          |           |           |
      Article Type  Base Colour  Gender
         Head         Head        Head
          |           |           |
       54 Classes   35 Classes   5 Classes
```

For the initial baseline, the ResNet50 backbone is frozen and only the classification heads are trained.

## Dataset

The project uses the Fashion Product Images (Small) dataset.

Dataset preparation included:

- Checking missing images and labels.
- Detecting duplicate images using image hashes.
- Removing duplicate groups with conflicting labels.
- Filtering classes with insufficient samples.
- Encoding target labels.
- Splitting the dataset using iterative multilabel stratification.

Final dataset:

| Split | Samples |
|---|---:|
| Training | 32,849 |
| Validation | 4,105 |
| Testing | 4,110 |
| **Total** | **41,064** |

Images are resized to 224 × 224 and normalized using ImageNet statistics. Random horizontal flipping is applied during training.

## Training

Baseline configuration:

| Parameter | Value |
|---|---|
| Backbone | ResNet50 |
| Pretrained weights | ImageNet |
| Batch size | 32 |
| Epochs | 10 |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Loss | CrossEntropyLoss |
| Backbone | Frozen |

Three CrossEntropyLoss values are calculated independently and summed into a single training loss.

## Baseline Results

The model was trained for 10 epochs. Epoch 9 produced the best validation loss.

Validation results:

| Metric | Article Type | Base Colour | Gender |
|---|---:|---:|---:|
| Accuracy | 88.26% | 60.83% | 89.94% |
| Macro F1 | 83.75% | 30.69% | 74.67% |
| Weighted F1 | 87.83% | 58.36% | 89.60% |

Colour classification is currently the weakest task. The large difference between accuracy and macro F1 indicates poor performance on several less frequent colour classes.

## Error Analysis

Confusion matrices were used to investigate classification errors.

Some frequently observed colour confusions include:

- Grey → Black
- Navy Blue → Black
- Cream → White
- Purple → Pink

These errors will be investigated further during model improvement.

## Project Structure

```text
fashion-ai/
├── configs/
├── data/
│   ├── raw/
│   └── processed/
├── experiments/
│   └── full_data_baseline/
│       └── checkpoints/
├── src/
│   ├── api/
│   │   └── routes/
│   ├── datasets/
│   ├── evaluation/
│   ├── inference/
│   ├── models/
│   ├── training/
│   └── utils/
├── notebooks/
├── tests/
├── Dockerfile
├── .dockerignore
├── requirements.txt
├── requirements-inference.txt
├── pyproject.toml
└── README.md
```

## Running the Project

### 1. Clone the Repository

```bash
git clone https://github.com/bilalahhmedd/fashion-ai.git
cd fashion-ai
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

Install the complete project dependencies:

```bash
pip install -r requirements.txt
```

For editable installation of the local Python package:

```bash
pip install -e .
```

### 4. Prepare the Dataset

Prepare the dataset according to the paths defined in the configuration file.

### 5. Run Training

```bash
python train.py --config configs/config.yaml
```

The training pipeline saves both the best validation checkpoint and the latest training checkpoint.

## Inference API

The project includes a FastAPI application that exposes the trained multi-task classification model through REST endpoints.

### API Features

- Load the trained model once during application startup.
- Accept fashion product images through file uploads.
- Validate image formats and dimensions.
- Generate predictions for article type, base colour, and gender.
- Return predicted labels, class indices, and confidence scores.
- Provide an API health-check endpoint.

### Run the API Locally

Start the application from the project root:

```bash
uvicorn src.api.main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Health check |
| POST | `/predict` | Fashion image classification |

### Swagger Documentation

FastAPI automatically generates interactive API documentation.

Open:

```text
http://127.0.0.1:8000/docs
```

Use the `/predict` endpoint to upload an image and inspect the model predictions.

## Docker

The inference application is packaged using Docker to provide a consistent and isolated runtime environment.

The Docker image includes:

- Python 3.10 runtime.
- CPU-based PyTorch and Torchvision.
- FastAPI and Uvicorn.
- Image preprocessing dependencies.
- Trained ResNet50 model checkpoint.
- Label mappings.
- Application source code.

The container runs the FastAPI inference application on port `8000`.

### Docker Prerequisites

Install Docker and ensure the Docker daemon is running.

Verify the installation:

```bash
docker --version
docker info
```

### Build the Docker Image

Run the following command from the project root:

```bash
docker build -t fashion-ai:1.0 .
```

This builds the Docker image using the project's `Dockerfile`.

### Run the Docker Container

```bash
docker run -d \
    --name fashion-ai-container \
    -p 8000:8000 \
    fashion-ai:1.0
```

The API will now be accessible through:

```text
http://localhost:8000
```

### Verify Container Status

```bash
docker ps
```

### View Container Logs

```bash
docker logs fashion-ai-container
```

Follow application logs in real time:

```bash
docker logs -f fashion-ai-container
```

### Test the API

Health check:

```bash
curl http://localhost:8000/health
```

Expected response:

```json
{
    "status": "healthy"
}
```

Open Swagger documentation:

```text
http://localhost:8000/docs
```

Use the `/predict` endpoint to upload a fashion image and verify the classification results.


## Current Status

The project currently includes:

- Fashion dataset preparation and validation.
- Multi-task ResNet50 model architecture.
- Frozen-backbone training baseline.
- Model evaluation and error analysis.
- Model inference pipeline.
- Image preprocessing and input validation.
- FastAPI REST API.
- Docker packaging for local execution.

The inference API has been successfully tested inside a locally running Docker container.

### Next Development Steps

- Partial fine-tuning of ResNet50.
- Experiments with class imbalance.
- Comparison of baseline and fine-tuned models.
- Improve colour classification performance.
- Implement fashion/non-fashion input validation.
- Further inference and API testing.