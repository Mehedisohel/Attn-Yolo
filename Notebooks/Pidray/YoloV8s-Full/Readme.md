# Attn-YOLO-s (YOLOv8s Full) on PIDray



## What this folder is

The full Attn-YOLO-s model on PIDray: YOLOv8s with all three modules — CSAF, EMA and ZGSF. "Full" means every module is on; the folder also holds the ablation notebooks that remove one module at a time, so the gain of each module can be read off the ladder below.

Attn-YOLO-s is the bigger variant of the model. YOLOv8s is not lightweight — the lightweight model is Attn-YOLO-n. Attn-YOLO-s was the first single model in this project to pass 0.70 hidden mAP50 on PIDray.

## Model

Attn-YOLO-s = YOLOv8s + CSAF + EMA + ZGSF.

- **CSAF — Channel-Spatial Attention Fusion.** Adopted from Diao et al., *Scientific Reports* 16, 8635 (2026). CSAF is not the authors' design; the paper adopts it and cites Diao et al. wherever CSAF is described. Parallel channel (SE-style) and spatial (CBAM-style) attention fused by a 1×1 convolution, at neck layers 12 and 15.
- **EMA — Efficient Multi-Scale Attention** (Ouyang et al., ICASSP 2023). Backbone layers 4, 6 and 8, groups 32.
- **ZGSF — Zero-Gated Softmax Fusion.** The authors' own design (formerly called GRF). Three fusion layers before the Detect head (layers 22–24, Detect at 25). At each location the three scales are mixed with a softmax over scales, and the fused result enters the residual stream through a scalar gate, `out = x + alpha·fused`, with alpha initialised to 0.
- **Loss:** stock YOLOv8 loss — CIoU + Distribution Focal Loss + BCE, weights 7.5 / 1.5 / 0.5. No Focal Loss and no Focal-GIoU in the main runs.

## Results (PIDray, seed 42, 90/10 split)

| Model | Easy | Hard | Hidden | Hidden mAP50-95 |
|---|---|---|---|---|
| YOLOv8s (stock) | 0.8781 | 0.8896 | 0.7006 | 0.5733 |
| + CSAF | 0.8882 | 0.8886 | 0.7093 | 0.5781 |
| + CSAF + EMA | 0.8725 | 0.8800 | 0.7185 | 0.5846 |
| + CSAF + EMA + ZGSF (full) | 0.8776 | 0.8870 | **0.7325** | **0.5966** |

Stepwise hidden gains: CSAF +0.0087, EMA +0.0092, ZGSF +0.0140. Full model size: 11,785,996 parameters, 31.7 GFLOPs.




## Training recipe (shared protocol)

| Setting | Value |
|---|---|
| Image size | 640 |
| Batch | 16 |
| Epochs | 100 |
| Patience | 10 |
| Seed | 42 (123 and 456 for the seed-check notebooks) |
| Train/val split | 90/10 of the train pool, seed 42 (26,511 train / 2,946 val) |
| Initialisation | COCO-pretrained |
| Loss | Stock YOLOv8 (CIoU + DFL + BCE) |
| Hardware | Kaggle Tesla T4 |

Dataset: PIDray, 47,677 images, 12 classes (Pliers, Wrench, HandCuffs, Hammer, Scissors, Powerbank, Baton, Gun, Sprayer, Knife, Lighter, Bullet). Train pool 29,457; test easy 9,482, hard 3,733, hidden 5,005. Hidden is the concealed-object split and the main number in the paper. Cite Wang et al., ICCV 2021.

## How to run

1. Open a notebook on Kaggle with a GPU (Tesla T4).
2. Attach the PIDray dataset and turn Internet on.
3. Run the cells top to bottom. A full 100-epoch run takes about 21 hours at 640, so it spans two 12-hour sessions — resume from `last.pt` in the second session (see the resume notebook).
4. Download `best.pt` and `last.pt` before the session ends, and keep the eval screenshot. Interrupt a running cell to stop; never stop the session mid-run.
5. Evaluate on the official test splits (easy, hard, hidden) at 640.

## Outputs

Each run writes `best.pt` and `last.pt` under its run folder, plus `results.csv` and the eval screenshots. `best.pt` is picked on the 10% validation split.
