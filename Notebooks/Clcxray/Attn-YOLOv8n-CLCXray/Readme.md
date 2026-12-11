# Attn-YOLOv8n on CLCXray

The full Attn-YOLO model (YOLOv8n + EMA + CSAF + ZGSF) retrained on CLCXray
as a cross-dataset check.

## Dataset

CLCXray: 9,564 images, 12 classes. Official split as published:
7,652 train / 956 validation / 956 test.

## Result

Official test: **0.6877 mAP50 / 0.5843 mAP50-95**.

## Setup

- Retrained from COCO weights, 100 epochs, image size 640
- EMA in the backbone (layers 4, 6, 8), CSAF in the neck (layers 12, 15),
  ZGSF gated residual fusion before the head
- Run on Kaggle

## Notebook

- Loads CLCXray and checks the official split counts
- Builds the YOLOv8n model with EMA, CSAF and ZGSF
- Trains, then evaluates on validation and the official test split
