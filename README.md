# Facial Expression Recognition + Valence/Arousal Estimation with CNNs

**Deep Learning (CS452) – Assignment 1 · NUCES FAST, Islamabad**

A multi-task PyTorch pipeline that predicts, from a 224×224 face image:

1. **Expression class** – 8 categories (0 Neutral, 1 Happy, 2 Sad, 3 Surprise, 4 Fear, 5 Disgust, 6 Anger, 7 Contempt)
2. **Valence and arousal** – continuous values in [-1, +1]

Three CNNs are trained and compared on accuracy, continuous-domain metrics, model size, training time and inference speed.

---

## Results (test set)

### Expression classification

| Model | Acc | F1 (macro) | Cohen's κ | Krippendorff's α | AUC | AUC-PR |
|---|---|---|---|---|---|---|
| ResNet-50 (ImageNet) | 0.4200 | 0.4167 | 0.3371 | 0.3377 | 0.7989 | 0.4370 |
| **EfficientNet-B0 (ImageNet)** | **0.4875** | **0.4868** | **0.4143** | **0.4144** | **0.8221** | **0.4786** |
| Custom SE-ResNet-18 | 0.4100 | 0.4060 | 0.3257 | 0.3255 | 0.7905 | 0.4322 |

### Valence / arousal regression

| Model | V-RMSE | V-CORR | V-SAGR | V-CCC | A-RMSE | A-CORR | A-SAGR | A-CCC |
|---|---|---|---|---|---|---|---|---|
| ResNet-50 | 0.4058 | 0.5283 | 0.7400 | 0.5017 | 0.3578 | 0.4192 | 0.8050 | 0.3837 |
| **EfficientNet-B0** | **0.3725** | **0.6106** | **0.7700** | **0.5770** | **0.3541** | **0.4541** | **0.8175** | **0.4303** |
| Custom SE-ResNet-18 | 0.4032 | 0.5588 | 0.7550 | 0.5464 | 0.3842 | 0.3829 | 0.7775 | 0.3690 |

### Cost

| Model | Params (M) | Train time (min) | Train s/epoch | Inference img/s (bs=64) | Latency ms (bs=1) |
|---|---|---|---|---|---|
| ResNet-50 | 24.05 | 43.8 | 219.1 | 827.7 | 9.16 |
| EfficientNet-B0 | 4.35 | 43.7 | 218.7 | 1520.4 | 12.88 |
| Custom SE-ResNet-18 | 11.40 | 40.3 | 201.4 | 2334.5 | 6.25 |

**Key takeaways**

- EfficientNet-B0 is best on every metric despite having the fewest parameters.
- All models overfit strongly (train acc ≈ 0.997 vs val acc ≈ 0.41–0.45). The training set has only 3,239 images and each epoch draws 40,000 samples (≈ 12 passes), so 12 epochs ≈ 148 passes. Fewer passes plus stronger regularisation is the main next step.
- For arousal, SAGR is high (≈ 0.8) while CCC is low (≈ 0.4): the direction is usually right, the magnitude is not. **CCC** is the most suitable metric for in-the-wild use because it penalises both low correlation and bias/scale mismatch.
- The test set has 400 images (accuracy standard error ≈ 2.5 pp) and results come from a single seed, so differences of ~1–3 pp between models are within noise.

The full write-up (architecture rationale, transfer learning, training curves, metric discussion, extra credit) is in the report.

---
### Training curves

**ResNet-50**

![ResNet-50 curves](results/resnet50/Resnet-50_curves.PNG)

**EfficientNet-B0**

![EfficientNet-B0 curves](results/efficientnet_b0/curves.png)

**Custom SE-ResNet-18**

![SE-ResNet-18 curves](results/se_resnet18/custom_resnet_18_curves.PNG)


---
### Qualitative results
### Confusion matrix (EfficientNet-B0, best model)

<img src="results/efficientnet_b0/confusion_matrix.png" width="450">

### Correct and incorrect test predictions (EfficientNet-B0)

![EfficientNet-B0 examples](results/efficientnet_b0/examples.png)

### Valence / arousal: predicted vs true

![EfficientNet-B0 V/A scatter](results/efficientnet_b0/va_scatter.png)


## Method

**Architecture:** shared CNN backbone → (a) classification head with 8 logits, (b) regression head with 2 outputs (valence, arousal).

| Model | Init | Params | Notes |
|---|---|---|---|
| ResNet-50 | ImageNet | 24.05 M | Residual baseline |
| EfficientNet-B0 | ImageNet | 4.35 M | Efficient baseline (compound scaling) |
| Custom SE-ResNet-18 | ResNet-18 ImageNet init | 11.40 M | ResNet-18 + Squeeze-and-Excitation blocks (extra credit) |

**Transfer learning:** two phases – (1) *head phase*: backbone frozen, train heads for 2 epochs; (2) *fine-tune phase*: unfreeze everything for 10 epochs with a lower backbone LR than head LR. The SE-ResNet-18 is fine-tuned end-to-end for 12 epochs.

**Training setup**

| | ResNet-50 | EfficientNet-B0 | SE-ResNet-18 |
|---|---|---|---|
| Batch size | 64 | 64 | 64 |
| Epochs | 2 + 10 | 2 + 10 | 0 + 12 |
| LR (backbone / head) | 1e-4 / 1e-3 | 2e-4 / 1e-3 | 2e-4 / 1e-3 |
| Optimizer | AdamW | AdamW | AdamW |
| Weight decay / dropout / grad. clip | 1e-2 / 0.3 / 1.0 | same | same |
| LR schedule (per phase) | linear warm-up (≤ 200 it.) + cosine decay to 1% | same | same |
| Mixed precision | Yes | Yes | Yes |
| Samples drawn / epoch | 40,000 (625 it.) | 40,000 | 40,000 |
| Best epoch | 11 | 6 | 9 |

**Loss:** class-weighted cross-entropy + λ·[MSE + (1 − CCC)] on valence/arousal (λ = 1; masked for invalid V/A; class weights ∝ (N/(K·n_c))^0.5, ≈ 1.0 here because the data are balanced).
**Augmentation (train only, on the fly):** RandomResizedCrop (0.8–1), horizontal flip, rotation ±15°, colour jitter, RandomErasing (p = 0.25).
**Checkpoint selection:** highest validation macro-F1 + mean(valence CCC, arousal CCC). Seed 42, Tesla T4 (Colab).

**Metrics:** Accuracy, F1, Cohen's κ, Krippendorff's α, AUC (OvR), AUC-PR for classification; RMSE, CORR, SAGR, CCC for valence/arousal (samples with value −2, i.e. Uncertain / No-face, are excluded from regression evaluation).

---

## Repository structure

> Adjust to your actual repo layout.

```
.
├── DL_A1_Affect_CNN_Pipeline.ipynb   # full pipeline (run on Colab GPU)
├── report/
│   └── <FastID>_Nooran_A1-CS452.pdf
├── results/
│   ├── dataset_splits.csv, eda_distributions.png, eda_samples.png
│   ├── table_*.csv               # comparison tables (incl. per-class F1)
│   └── <model>/                  # resnet50, efficientnet_b0, se_resnet18
│       ├── results.json, history.csv
│       ├── curves.png            # training graphs
│       ├── confusion_matrix.png
│       ├── va_scatter.png        # predicted vs true valence/arousal
│       └── examples.png          # correct / incorrect test images
└── README.md
```

The notebook is organised into modular, documented components: **`CFG` → label index/cache → splits → class weights → `AffectDataset` + augmentation → `MultiTaskNet` / `SEBasicBlock` / `ModelSpec` → `MultiTaskLoss` + metrics → `Trainer` (resumable) → `run_experiment` → comparison tables, curves, confusion matrices, example images**.

---

## Dataset

![Class distribution and valence/arousal](results/eda_distributions.png)
AffectNet-style face dataset provided for the course: 3,999 annotated 224×224 RGB face crops, balanced over the 8 expressions. Per image: expression ID, valence, arousal, 68 facial landmarks, stored as `.npy` files. The dataset is **not** included in this repository (course-provided, access via FAST email).

No official train/test folders were found, so the notebook splits the data (seed 42, stratified): **train 3,239 · validation 360 · test 400** (test = 10% of all images, validation = 10% of the rest). All samples have valid valence/arousal values.

---

## How to run

1. Open the notebook in Google Colab and select **Runtime → Change runtime type → GPU**.
2. Upload the dataset zip to Google Drive and set `DRIVE_ZIP` (and `OUT_DIR`) in the `CFG` cell.
3. Run all cells top to bottom. The notebook copies and unzips the data to local Colab disk (much faster than reading from Drive), builds the annotation index, trains each model, evaluates on the test set and saves plots and tables to the output folder.

**Requirements:** Python 3.10+, PyTorch, torchvision, scikit-learn, numpy, pandas, matplotlib, Pillow, tqdm (all preinstalled on Colab).

---

## Known limitations and next steps

- **Overfitting from a tiny training set:** 3,239 images seen ≈ 148 times (12 epochs × 40,000 draws). Next: one pass per epoch (`SAMPLES_PER_EPOCH = None`, ≈ 12× faster), fewer epochs, label smoothing, mixup/cutmix, RandAugment, EMA.
- **Small test set (400 images):** use several seeds or k-fold cross-validation and report mean ± std.
- **Training throughput (~180–200 img/s) is far below inference throughput**, so data loading is the likely bottleneck → cache decoded images in RAM (the whole dataset is ≈ 0.6 GB) and increase workers.

---

## Author

**Nooran Ishtiaq** – B.S. Data Science, FAST-NUCES Islamabad
GitHub: [NooranIshtiaq](https://github.com/NooranIshtiaq) · LinkedIn: [nooran-ishtiaq](https://linkedin.com/in/nooran-ishtiaq-727577321/)

*Academic project for CS452 Deep Learning, NUCES FAST Islamabad.*
