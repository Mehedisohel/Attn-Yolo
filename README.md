# Attn-YOLO: X-ray Contraband Detection on PIDray

Attn-YOLO is a lightweight YOLOv8-based detector for prohibited items in X-ray baggage scans. Three attention and fusion modules join the stock YOLOv8 backbone and neck — CSAF, EMA, and the authors' own Zero-Gated Softmax Fusion (ZGSF) — and the model is evaluated on PIDray, with cross-dataset checks on CLCXray and HiXray. The model is the basis of a journal paper in preparation.

## Repository layout

```
.
├── Notebooks/
│   ├── Pidray/      # PIDray training and evaluation notebooks (v8n, v8s)
│   ├── Clcxray/     # CLCXray cross-dataset notebooks (v8n, v8s)
│   └── Hixray/      # HiXray cross-dataset notebook (v8s)
└── Paper/           # Journal paper draft (PDF) and figures
    ├── attn-yolo-paper.pdf
    └── figures/     # Fig. 1-8 as used in the paper
```

## Model

Attn-YOLO = YOLOv8 + CSAF + EMA + ZGSF.

- **Backbones:** YOLOv8n (Attn-YOLO-n, the lightweight model) and YOLOv8s (Attn-YOLO-s).
- **CSAF — Channel-Spatial Attention Fusion.** Adopted from Diao et al., *Scientific Reports* 16, 8635 (2026). CSAF is not the authors' design; the paper adopts it and cites Diao et al. wherever CSAF is described. Parallel channel (SE-style) and spatial (CBAM-style) attention are fused by a 1×1 convolution, placed at neck layers 12 and 15.
- **EMA — Efficient Multi-Scale Attention** (Ouyang et al., ICASSP 2023). Installed in the backbone at layers 4, 6 and 8, groups 32.
- **ZGSF — Zero-Gated Softmax Fusion.** The authors' own design (formerly called GRF). Three fusion layers sit before the Detect head (layers 22–24, Detect at 25). At each location the three scales are mixed with a softmax over scales, and the fused result enters the residual stream through a scalar gate, `out = x + alpha·fused`, with alpha initialised to 0 — so at the start of training the module is exactly the model without fusion. ZGSF adds 118,732 parameters at nano scale and uses no sigmoid; the gate is a plain scalar.
- **Loss:** stock YOLOv8 loss — CIoU + Distribution Focal Loss + BCE, weights 7.5 / 1.5 / 0.5. No Focal Loss and no Focal-GIoU in the main runs.

## Datasets

### PIDray

- 47,677 images, 12 classes: Pliers, Wrench, HandCuffs, Hammer, Scissors, Powerbank, Baton, Gun, Sprayer, Knife, Lighter, Bullet.
- Train pool 29,457 images; test splits easy 9,482, hard 3,733, hidden 5,005.
- Hidden is the concealed-object split and the main number in the paper.
- Cite Wang et al., ICCV 2021 (see Citation).

### CLCXray (cross-dataset check only)


- Hugging Face dataset `FrenchCastle/xray-baggages-customs`: 9,564 images (train 7,652, val 956, test 956), 22,111 boxes.
- Hugging Face relabels the 12 classes into 4 unified classes, so the original 12 are rebuilt from `attributes.original_label` before training: blade, scissors, knife, dagger, SwissArmyKnife, PlasticBottle, Cans, VacuumCup, GlassBottle, CartonDrinks, Tin, SprayCans.
- Every CLCXray number in this repo uses the official test split.
- Do not use the incomplete Drive/Kaggle copy of CLCXray: its train folder holds only 3,194 of 7,652 images.

### HiXray (cross-dataset check only)

- 45,364 images, 8 classes, official split train 36,295 / test 9,069. The v8s cross-dataset notebook is in `Notebooks/Hixray/`.

## Training recipe (shared protocol)

| Setting | Value |
|---|---|
| Image size | 640 |
| Batch | 16 |
| Epochs | 100 |
| Patience | 10 |
| Seed | 42 |
| Train/val split | 90/10 of the train pool, seed 42 (26,511 train / 2,946 val on PIDray) |
| Initialisation | COCO-pretrained |
| Loss | Stock YOLOv8 (CIoU + DFL + BCE) |
| Hardware | Kaggle Tesla T4 |

## Results

PIDray (mAP50, seed 42; hidden mAP50-95 in the last column):

| Model | Easy | Hard | Hidden | Hidden mAP50-95 | Params | GFLOPs |
|---|---|---|---|---|---|---|
| Attn-YOLO-n | 0.8522 | 0.8633 | 0.6799 | 0.5344 | 3,299,828 | 9.4 |
| Attn-YOLO-s | 0.8776 | 0.8870 | 0.7325 | 0.5966 | 11,785,996 | 30.0 |

- Hidden is the main number. Attn-YOLO-n improves over the no-fusion model (Row 6, 0.6735) by 0.49 points, and Attn-YOLO-s is the first single model over 0.70 on hidden.

- Gate ablation ( nano, hidden): ZGSF 0.6799 vs ASFF 0.6709 — the gate is worth +0.0090, and fusion without the gate does not beat the no-fusion model.

CLCXray (official test, mAP50):

| Model | mAP50 |
|---|---|
| Attn-YOLO-n | 0.6877 |
| Attn-YOLO-s | 0.7266 |

HiXray (official test, mAP50, cross-dataset check): Attn-YOLO-s 0.8211.



## Folder contents

### `Notebooks/Pidray/`

PIDray training and evaluation notebooks: the full Attn-YOLOv8n run and the
full Attn-YOLOv8s run (part 1 and part 2 resume). Each folder has its own
README.

### `Notebooks/Clcxray/`

CLCXray cross-dataset notebooks (v8n and v8s), retrained from COCO weights
and tested on the official test split. Each folder has its own README.

### `Notebooks/Hixray/`

HiXray cross-dataset notebook (v8s), retrained from COCO weights and tested
on the official test split.

### `Paper/`

The journal paper draft (`attn-yolo-paper.pdf`) and its figures
(`figures/`, Fig. 1-8).



## Setup and how to run

Requirements: Python, PyTorch, `ultralytics==8.4.213`.

1. Open a notebook on Kaggle with a Tesla T4 GPU.
2. Attach the dataset (PIDray Kaggle dataset, or the CLCXray Hugging Face copy) and turn Internet on.
3. Run the notebook top to bottom.
4. Download `best.pt` and `last.pt` before the session ends.
5. If a session ends mid-run, resume from `last.pt` in a new session. Never stop a session mid-run; interrupt the running cell instead.

## Authors

- Mohammad Mehedi Sohel — (Joint first author)
- Intesar Hossain — (Joint first author)
- Isthehuj Monsoor
- Antu Chowdhury — (Corresponding author)

All authors are at the Department of Computer Science and Engineering, East Delta University.


## Citation

PIDray dataset:

```bibtex
@inproceedings{wang2021pidray,
  title     = {Towards Real-World Prohibited Item Detection: A Large-Scale X-ray Benchmark},
  author    = {Wang, Boying and Zhang, Libo and Wen, Longyin and Liu, Xianglong and Wu, Yanjun},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year      = {2021}
}
```

The paper itself (in preparation):



