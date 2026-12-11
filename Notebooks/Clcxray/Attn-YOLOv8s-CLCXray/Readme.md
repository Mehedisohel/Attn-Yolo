# Attn-YOLOv8s on CLCXray

Attn-YOLOv8s (YOLOv8s + EMA + CSAF + ZGSF) retrained on CLCXray to check how the model does on a different dataset.
EMA sits in the backbone (layers 4, 6, 8), CSAF in the neck (layers 12, 15), and ZGSF is a gated residual fusion before the detection head.

CLCXray has 9,564 images in 12 classes. The official split is used as it is: 7,652 train, 956 validation, 956 test.

Result on the official test split: mAP50 0.7266, mAP50-95 0.6116.
Retrained from COCO weights on Kaggle for 150 epochs at 640x640 with stronger augmentation.

The notebook:
- Downloads the dataset and checks the counts and labels
- Converts the annotations to YOLO format
- Builds the model with the three modules
- Trains and evaluates on the official test split
