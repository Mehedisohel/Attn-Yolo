# Attn-YOLOv8s on HiXray

Attn-YOLOv8s (YOLOv8s + EMA + CSAF + ZGSF) retrained on HiXray to check how the model does on a different dataset.
EMA sits in the backbone (layers 4, 6, 8), CSAF in the neck (layers 12, 15), and ZGSF is a gated residual fusion before the detection head.

HiXray has 45,364 images in 8 classes. The official split is 36,295 train pool and 9,069 test. 3,630 images are held out from the train pool for validation, so the model trains on 32,665 images.

Result on the official test split: mAP50 0.8211, mAP50-95 0.5085.
Trained on Kaggle for 100 epochs at 640x640 with the same recipe as the PIDray run.

The notebook:
- Loads the dataset and converts the annotations to YOLO format
- Makes the train/val split from the official train pool
- Builds the model with the three modules
- Trains and evaluates on the official test split
