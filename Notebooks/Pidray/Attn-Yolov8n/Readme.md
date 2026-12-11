# Attn-YOLOv8n on PIDray

Training and evaluation of Attn-YOLOv8n (YOLOv8n + EMA + CSAF + ZGSF) on the PIDray dataset.
EMA sits in the backbone (layers 4, 6, 8), CSAF in the neck (layers 12, 15), and ZGSF is a gated residual fusion before the detection head.

PIDray has 47,677 X-ray baggage images in 12 classes. The training pool is split 90/10 into 26,511 train and 2,946 validation images. Evaluation is on the official test splits, mainly Hidden (5,005 images).

Result on PIDray Hidden: mAP50 0.6799, mAP50-95 0.5344.
Trained on Kaggle for 100 epochs at 640x640.

The notebook:
- Converts the COCO annotations to YOLO format and makes the train/val split
- Defines the EMA, CSAF and ZGSF modules and builds the model
- Trains the model
- Evaluates on the Easy, Hard and Hidden test splits
- Plots the evaluation artifacts
