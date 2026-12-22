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
├── src/
│   ├── datasets/
│   ├── models/
│   ├── training/
│   ├── evaluation/
│   └── utils/
├── notebooks/
├── experiments/
├── checkpoints/
├── train.py
├── pyproject.toml
└── README.md
```

## Running the Project

Clone the repository:

```bash
git clone https://github.com/bilalahhmedd/fashion-ai.git
cd fashion-ai
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -e .
```

Prepare the dataset according to the paths defined in the configuration file, then run:

```bash
python train.py --config configs/config.yaml
```

The training pipeline saves both the best validation checkpoint and the latest training checkpoint.

## Current Status

The frozen-backbone baseline has been implemented and evaluated.

Next development steps:

- Partial fine-tuning of ResNet50.
- Experiments with class imbalance.
- Comparison of baseline and fine-tuned models.
- Development of an inference pipeline.
- FastAPI integration.
- Docker packaging.