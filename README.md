# EcoCycle AI Service

## Overview
This package contains the EcoCycle waste-classification AI service using a fine-tuned MobileNetV2 model.

The model classifies one image into one of six classes:
- cardboard
- glass
- metal
- paper
- plastic
- trash

The model performs image classification only. It does not detect multiple objects, estimate weight, identify product subtypes, or calculate reward points.

## Requirements
- Python 3.12
- pip

## Installation

Install dependencies:

    pip install -r requirements.txt

## Run the API

Run from the package root directory:

    uvicorn src.api:app --host 0.0.0.0 --port 8000

## Endpoints
- GET /health
- POST /predict
- GET /docs

For POST /predict, send multipart/form-data with the image in the field named file.

Accepted formats: JPEG, PNG, WebP.
Maximum upload size: 10 MB.

## Evaluation

Held-out test split: 377 images.

| Metric | Result |
|---|---:|
| Accuracy | 86.47% |
| Macro Precision | 85.07% |
| Macro Recall | 85.87% |
| Macro F1-score | 85.39% |

These results describe the held-out TrashNet test split and do not guarantee identical performance on real-world images.
