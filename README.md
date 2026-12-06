# Attn-YOLO: X-ray Contraband Detection on PIDray

Attn-YOLO is a lightweight YOLOv8-based detector for prohibited items in X-ray baggage scans. Three attention and fusion modules join the stock YOLOv8 backbone and neck — CSAF, EMA, and the authors' own Zero-Gated Softmax Fusion (ZGSF) — and the model is evaluated on PIDray, with cross-dataset checks on CLCXray and HiXray. The model is the basis of a journal paper in preparation.

## Repository layout

```
.
├── notebook/
│   ├── pidray/      # PIDray training and evaluation notebooks
│   └── Clcxray/     # CLCXray cross-dataset evaluation notebooks
└── Paper/           # Journal paper draft (LaTeX, figures, Supplement)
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

### CLCXray

- Hugging Face dataset `FrenchCastle/xray-baggages-customs`: 9,564 images (train 7,652, val 956, test 956), 22,111 boxes.
- Hugging Face relabels the 12 classes into 4 unified classes, so the original 12 are rebuilt from `attributes.original_label` before training: blade, scissors, knife, dagger, SwissArmyKnife, PlasticBottle, Cans, VacuumCup, GlassBottle, CartonDrinks, Tin, SprayCans.
- Every CLCXray number in this repo uses the official test split.
- Do not use the incomplete Drive/Kaggle copy of CLCXray: its train folder holds only 3,194 of 7,652 images.

### HiXray (cross-dataset check only)

- 45,364 images, 8 classes, official split train 36,295 / test 9,069. No notebook folder for HiXray lives in this repo; the HiXray result is reported in the paper only.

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
| Attn-YOLO-n | 0.8522 | 0.8633 | 0.6799 | 0.5394 | 3,299,828 | 9.4 |
| Attn-YOLO-s | 0.8776 | 0.8870 | 0.7325 | 0.5966 | 11,785,996 | 31.7 |

- Hidden is the main number. Attn-YOLO-n improves over the no-fusion model (Row 6, 0.6735) by 0.49 points, and Attn-YOLO-s is the first single model over 0.70 on hidden.

- Gate ablation ( nano, hidden): ZGSF 0.6799 vs ASFF 0.6709 — the gate is worth +0.0090, and fusion without the gate does not beat the no-fusion model.

CLCXray (official test, mAP50):

| Model | mAP50 |
|---|---|
| Attn-YOLO-n | 0.6877 |
| Attn-YOLO-s | 0.716 |

HiXray (official test, mAP50, cross-dataset check): Attn-YOLO-s 0.8211.

Sensors 2024 reports a hidden figure of 0.791, but it is not ranked against the numbers above: it changed the training data (gun oversampled ×4, 300/450 epochs, mosaic 1.0 + mixup 0.5), so it is not like-for-like. It is discussed in the paper text, not in the comparison table.

## Folder contents

### `notebook/pidray/`

PIDray training and evaluation notebooks. Every notebook trains and evaluates the same Attn-YOLO recipe above unless its name says otherwise. Notebooks confirmed in the workspace:




### `notebook/Clcxray/`

CLCXray cross-dataset evaluation notebooks. The recipe is the same Attn-YOLO model trained separately on CLCXray and tested on its official test split. Notebooks confirmed in the workspace:


- `Yolo V8s CLCXray.ipynb` — Attn-YOLO-s, (official test 0.716).



### `Paper/`

The journal paper draft (LaTeX sources, figures, Supplement). Files confirmed in the workspace:

- `pidray_paper_results_section_5.md` / `.tex` / `.pdf` — Results §5, drafted: 5.1 Ablation, 5.2 Comparison with prior work, 5.3 Qualitative analysis (Grad-CAM), 5.4 Cross-dataset evaluation.
- `pidray_paper_supplement.md` / `.tex` — Supplement S1–S8: S1 CLCXray cross-validation, S2 confusion matrices, S3 precision–recall curves, S4 per-class AP, S5 training curves, S6 reproducibility settings, S7 tables moved from the main text, S8 PIDray class distribution.
- `gradcam_baseline_vs_full_3rows.png` / `gradcam_baseline_vs_full_combined.pdf` — the §5.3 Grad-CAM figure (one page, no margins): three Hidden images (Scissors, Sprayer, Powerbank), original vs baseline vs full model.
- `gradcam_figure.tex` — LaTeX figure include for the Grad-CAM figure.
- `gradcam_section_5_3_draft.md` — the §5.3 paragraph draft, in plain text and LaTeX.
- `pidray_paper_preliminaries_draft.md` — Preliminaries draft.
- `pidray_paper_dataset_section_m6_r1_2026-12-03.md` — Methods dataset section (M6).
- `pidray_paper_references.bib` — 26 references.
- `pidray-papers/` — reference PDFs of the PIDray dataset papers (ICCV 2021 and IJCV 2023 versions).

The §5.3 Grad-CAM paragraph uses only the 3 images in the combined figure: the full model puts 14.3% of its heat inside the predicted box against 8.7% for the baseline (Scissors 21% vs 14%, Sprayer 9% vs 4%, Powerbank 13% vs 8%).

## Setup and how to run

Requirements: Python, PyTorch, `ultralytics==8.4.213`.

1. Open a notebook on Kaggle with a Tesla T4 GPU.
2. Attach the dataset (PIDray Kaggle dataset, or the CLCXray Hugging Face copy) and turn Internet on.
3. Run the notebook top to bottom.
4. Download `best.pt` and `last.pt` before the session ends.
5. If a session ends mid-run, resume from `last.pt` in a new session. Never stop a session mid-run; interrupt the running cell instead.

## Authors

- Mohammad Mehedi Sohel and Intesar Hossain — joint first authors

- Antu Chaudhury — corresponding author

All authors are at the Department of Computer Science and Engineering, East Delta University.

## Paper status

Journal paper in preparation, targeting a Springer/Nature journal. Results §5 is drafted (Ablation, Comparison, Qualitative / Grad-CAM, Cross-dataset evaluation) and the Supplement (S1–S8) is drafted. The §5.4 framing leads with the CLCXray direct win (0.716 vs stock YOLOv8n 0.702 and YOLO-CBF 0.707 on the same official test) and treats HiXray as a transfer and efficiency story, never as a claim of best on HiXray.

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

```bibtex
@article{sohel2026attnyolo,
  author  = {Sohel, Mohammad Mehedi and Hossain, Intesar and Monsoor, Isthahuj and Chaudhury, Antu},
  title   = {[Title to be confirmed]},
  journal = {[Journal to be confirmed]},
  year    = {2026},
  note    = {In preparation}
}
```
