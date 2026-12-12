# Unfake — AI-Generated Image Detection Project Guide

> **Goal:** Build a lightweight, generalizable binary classifier (**Real vs. AI-Generated**) in **Python + PyTorch**, trained on **Kaggle**, that detects synthetic images across multiple AI generators (not just a single tool).

---

## Table of Contents
1. [Executive Decisions: Model & Dataset](#1-executive-decisions-model--dataset)
2. [Kaggle Environment Constraints & Best Practices](#2-kaggle-environment-constraints--best-practices)
3. [Pre-Project Team Curriculum](#3-pre-project-team-curriculum)
4. [Full Project Roadmap](#4-full-project-roadmap)
5. [Technical Architecture & Implementation Blueprint](#5-technical-architecture--implementation-blueprint)
6. [Testing, Validation & Robustness Suite](#6-testing-validation--robustness-suite)
7. [Team Collaboration Workflow (Git + Kaggle)](#7-team-collaboration-workflow-git--kaggle)

---

## 1. Executive Decisions: Model & Dataset

### 1.1 Dataset Research & Recommendation

First, a quick clarification on naming: **"SciFake"** almost certainly refers to **CIFAKE** (*CIFAR-10 + Fake*, bird et al.), one of the most common introductory datasets on Kaggle. Below is how the main candidate datasets compare for your specific goal—**detecting images across multiple different AI generators on Kaggle**.

| Dataset | Scale | Generators Included | Native Resolution | Kaggle Feasibility | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **CIFAKE** *(often called "SciFake")* | 120,000 images (60k real CIFAR-10, 60k fake) | **1 generator only** (Stable Diffusion v1.4) | **32 × 32 px** (downscaled from 512 × 512) | Very easy (~100 MB) | **Not recommended as primary.** Only 1 generator, and 32×32 resolution blurs out high-frequency forensic artifacts. Models trained here fail on real-world HD AI images. |
| **GenImage (Full)** | ~2.6M+ images (~1.28M real ImageNet, ~1.3M fake) | **8 generators:** ADM, BigGAN, GLIDE, Midjourney, SD v1.4, SD v1.5, VQDM, Wukong | Mixed native (128×128 BigGAN; 512×512+ Diffusion) | **Impractical** (hundreds of GBs; far exceeds Kaggle's 20 GB working/dataset limits) | **Too large** for free Kaggle Notebooks. |
| **`tiny-genimage`** (`yangsangtai/tiny-genimage`) | ~35,000 images (~5,000 per generator split, balanced real/fake) | **7–8 generators** from GenImage (ADM, BigGAN, GLIDE, Midjourney, SD v1.5, VQDM, Wukong; SD v1.4 is omitted/modified in some tiny splits) | Native variable resolutions (128×128 to 512×512+) | **Ideal (~8.36 GB)** — fits easily in Kaggle Notebooks & trains fast | **Primary Recommendation.** Multi-generator, native diffusion resolutions, manageable size. |
| **`ArtiFact`** (`awsaf49/artifact-dataset`) | ~2.49M images total (~965k real, ~1.5M fake) | **25 generators:** 13 GANs + 7 Diffusion + 5 Misc, across 8 real sources | Pre-cropped/resized **200 × 200 px** | **Feasible (~31.58 GB)** if you stream/sample a balanced subset (e.g., 50k–100k images via `metadata.csv`) | **Strong Alternative / Cross-Test Set.** Best diversity (GANs + Diffusion) and includes real-world degradations (JPEG, cropping). |

#### Final Dataset Strategy
1. **Primary Training & Validation Dataset:** **`yangsangtai/tiny-genimage`** on Kaggle (~8.36 GB).
   - Gives you both **GANs (BigGAN)** and **multiple Diffusion models (Midjourney, Stable Diffusion v1.5, ADM, GLIDE, VQDM, Wukong)** at realistic resolutions.
   - Enables **Leave-One-Generator-Out (LOGO)** testing—e.g., training on 6 generators and testing on **Midjourney** to prove your model detects *unseen* AI tools.
2. **Optional Out-of-Distribution (OOD) Test Set:** Sample 2,000–5,000 images from **`awsaf49/artifact-dataset`** plus a small manual team test folder (~50–100 modern images from DALL-E 3, Flux, Midjourney v6, and real smartphone photos) to verify real-world performance beyond 2023 generators.

---

### 1.2 Model Research & Recommendation: EfficientNet-B0 vs. ResNet

You want a model that is **small, fast to fine-tune on Kaggle, and accurate on subtle visual artifacts**.

| Model (`torchvision.models`) | Parameters | Default Input | Key Inductive Bias | Kaggle T4 Speed | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`efficientnet_b0`** | **~5.3M** | 224 × 224 | Compound scaling + Mobile Inverted Bottlenecks (MBConv) + **Squeeze-and-Excitation (SE)** channel attention | **Very Fast** (~3–5 min/epoch on ~30k images with AMP) | **Primary Choice.** Best accuracy-per-parameter ratio; SE blocks and depthwise convolutions are strong at capturing subtle local texture & frequency anomalies. |
| **`resnet18`** | ~11.7M | 224 × 224 | Standard 3×3 residual blocks + skip connections | Very Fast | Good lightweight baseline, slightly less expressive on fine texture details than EfficientNet-B0. |
| **`resnet50`** | ~25.6M | 224 × 224 | Bottleneck (1×1 → 3×3 → 1×1) residual blocks | Moderate (~2–3× slower than B0) | **Baseline Comparison Model.** Classic academic benchmark in digital forensics; great for an A/B comparison table in your final report. |

#### Final Model Strategy
- **Main Model:** **`efficientnet_b0`** pretrained on ImageNet (`EfficientNet_B0_Weights.DEFAULT`), fine-tuned in **two stages** (head warmup → full/partial unfreezing).
- **Baseline Comparison:** **`resnet18`** or **`resnet50`** trained on the *exact same split and preprocessing* so your team can scientifically compare performance, model size, and inference speed.

---

## 2. Kaggle Environment Constraints & Best Practices

Knowing Kaggle's hardware limits early prevents wasted GPU hours:

- **GPUs:** Dual NVIDIA T4 (`T4 x2`) available in Kaggle Notebooks.
- **GPU Quota:** **30 hours/week** (resets weekly on Saturdays at 00:00 UTC). *Tip: Prototype data loaders and debug shapes on CPU first before turning on GPU!*
- **Session Limits:**
  - Max **12 hours** per continuous run.
  - **20-minute idle timeout** in interactive sessions. Use **"Save & Run All"** (background commit) for longer training runs so you don't lose progress if your browser disconnects.
- **CPU / RAM / Disk:**
  - **4 CPU cores**, ~29–30 GB RAM → set `DataLoader(..., num_workers=2, pin_memory=True)` (higher `num_workers` can stall or crash Kaggle containers).
  - **`/kaggle/working` limit:** **20 GB** persistent storage per notebook. Save only best model weights (`.pt`, ~20–100 MB), metrics JSON/CSVs, and plots—never copy the raw dataset into `/kaggle/working`.

---

## 3. Pre-Project Team Curriculum

Before writing production training code, every team member should complete these **5 core learning modules** (~4–6 hours total self-study + small sandbox exercises). Divide and review together in a kickoff meeting.

### Module 1: Python & PyTorch Essentials
- **What to learn:**
  - Tensors, GPU placement (`.to(device)`), and shapes (`[Batch, Channels, Height, Width]`).
  - Writing a custom `torch.utils.data.Dataset` (`__len__`, `__getitem__`) and configuring `DataLoader`.
  - The standard 5-step training loop:
    1. Forward pass (`logits = model(x)`)
    2. Loss calculation (`loss = criterion(logits, y)`)
    3. Clear old gradients (`optimizer.zero_grad()`)
    4. Backpropagation (`loss.backward()`)
    5. Weight update (`optimizer.step()`)
  - Crucial switches: `model.train()` vs. `model.eval()` and `with torch.no_grad():` during validation/testing.
- **Check-off task:** Load 1 batch of images from a folder using `DataLoader` and print tensor shapes and labels.

### Module 2: CNN Architectures (ResNet & EfficientNet)
- **What to learn:**
  - How CNNs extract low-level edges/textures in early layers and high-level semantics in deeper layers.
  - Why **ResNet** uses skip connections (`x + F(x)`) to prevent vanishing gradients.
  - How **EfficientNet-B0** uses compound scaling (depth, width, resolution), depthwise separable convolutions (fewer parameters), and **Squeeze-and-Excitation (SE)** blocks (channel-wise attention).
- **Check-off task:** Load `torchvision.models.efficientnet_b0` and inspect `model.classifier` to see how to replace the 1000-class head with a 1-logit binary head.

### Module 3: Transfer Learning & Fine-Tuning
- **What to learn:**
  - Why pretrained ImageNet weights work even for AI forensics (early filters already detect edges, textures, and noise patterns).
  - **Two-Stage Training ("training it a little bit" properly):**
    - *Stage 1 (Linear Probing / Warmup):* Freeze backbone (`param.requires_grad = False`), train only the new classifier head for 2–3 epochs so random head weights don't wreck pretrained convolutional filters.
    - *Stage 2 (Fine-Tuning):* Unfreeze the backbone (or top blocks) with a **small learning rate** (`1e-4` for backbone, `1e-3` for head) + Cosine Annealing scheduler.
  - `BCEWithLogitsLoss` (1 output neuron + sigmoid at inference) vs. `CrossEntropyLoss` (2 output neurons).
- **Check-off task:** Write a helper function that freezes/unfreezes backbone parameters and verifies trainable parameter counts.

### Module 4: AI-Generated Image Forensics (Crucial Domain Knowledge!)
Standard image classification teaches models *what* an object is (cat vs. dog). AI detection requires looking at *how* the pixels were formed. Every teammate must understand these **three traps**:
1. **The JPEG / Format Shortcut Trap:**
   - If real images in a dataset are compressed `.jpg`s from the web and AI images are lossless `.png`s, a CNN will lazily learn **"PNG = Fake, JPEG = Real"** instead of learning generative artifacts—and fail completely on WhatsApp/Instagram/X re-uploads.
   - *Solution:* Apply **random JPEG compression augmentation** (`Quality = 50..95`) during training so both classes experience compression noise.
2. **The Resizing Trap:**
   - Naive `Resize(224, 224)` interpolates pixels and **blurs away high-frequency artifacts** (diffusion upsampling grids, subtle noise residuals).
   - *Solution:* Prefer **`RandomCrop(224)`** (if image ≥ 224×224, otherwise resize shortest edge first) during training and **`CenterCrop(224)`** (or multi-crop averaging) during evaluation. *Compare Resize vs. Crop as an experiment!*
3. **Destructive vs. Safe Augmentations:**
   - **Safe:** Horizontal flips, 90° rotations, mild JPEG compression.
   - **Use carefully / avoid:** Heavy Gaussian blur, heavy noise, CutMix/MixUp (can destroy or confuse forensic pixel boundaries).

### Module 5: Evaluation Metrics Beyond Accuracy
- **What to learn:**
  - **ROC-AUC** (threshold-independent separability — the gold standard for binary detectors).
  - **Precision, Recall, and F1-Score** (understanding False Positives: accusing a real photo of being AI, vs. False Negatives: missing an AI image).
  - **Cross-Generator Generalization:** Testing on a generator *never seen during training* (Leave-One-Generator-Out).

---

## 4. Full Project Roadmap

Designed as a **6-Phase, ~4-Week Plan** (easily adaptable to 2–3 weeks if compressed).

### Phase 1: Repository Setup & Dataset Audit (Days 1–4)
- **Objectives:**
  - Set up GitHub repo structure, `.gitignore`, and shared Kaggle Notebook workspace.
  - Attach `yangsangtai/tiny-genimage` in Kaggle and run an **Exploratory Data Analysis (EDA)** notebook.
- **Checklist:**
  - [ ] Count images per generator (`ADM`, `BigGAN`, `GLIDE`, `Midjourney`, `SD1.5`, `VQDM`, `Wukong`) and verify Real/Fake class balance.
  - [ ] Inspect file extensions (`.png`, `.jpg`, `.jpeg`), color modes (`RGB`, `RGBA`, `L`), and image dimensions `(W, H)` per generator.
  - [ ] Check for **dataset bias** (e.g., are all Real images JPEG and all Fake images PNG? Are BigGAN images 128×128 while Diffusion images are 512×512?).
  - [ ] Scan for corrupted/unreadable image files and log them.
- **Deliverable:** `notebooks/01_eda_tiny_genimage.ipynb` + summary tables of image counts/sizes/formats.

### Phase 2: Data Pipeline & Splitting Strategy (Days 5–8)
- **Objectives:**
  - Build a clean, deterministic dataset manifest (`train.csv`, `val.csv`, `test.csv`) + a **Leave-One-Generator-Out (LOGO)** split (e.g., hold out `Midjourney` completely for unseen-generator testing).
  - Implement PyTorch `Dataset` and anti-shortcut preprocessing transforms.
- **Checklist:**
  - [ ] Create deterministic splits (fixed `seed=42`) ensuring **no data leakage** between train, val, and test.
  - [ ] Implement `AIGenDataset` returning `(image_tensor, label, generator_name)`.
  - [ ] Implement two transform modes via config: `crop_preserve` (RandomCrop 224 + fallback resize if `< 224`) and `standard_resize` (Resize 224) for ablation testing.
  - [ ] Add optional random JPEG compression augmentation (`albumentations.ImageCompression`).
  - [ ] Run a **1-batch overfit sanity test** (verify model reaches ~100% accuracy on 32 images to confirm zero bugs in labels/loss/gradients).
- **Deliverable:** `src/dataset.py`, `src/transforms.py`, and passing smoke test.

### Phase 3: Baseline Models & Stage-1 Training (Days 9–12)
- **Objectives:**
  - Establish reproducible baselines using `efficientnet_b0` and `resnet18` / `resnet50` on a subset or full `tiny-genimage`.
- **Checklist:**
  - [ ] Implement `src/models.py` factory supporting `efficientnet_b0`, `resnet18`, `resnet50`.
  - [ ] Train **ResNet baseline** (frozen warmup + fine-tune) and log validation metrics.
  - [ ] Train **EfficientNet-B0 Stage 1** (frozen backbone, head only, 2–3 epochs).
  - [ ] Save best checkpoints (`.pt`) and training curves (loss, accuracy, ROC-AUC).
- **Deliverable:** Baseline experiment rows in `EXPERIMENTS.md` + baseline checkpoints.

### Phase 4: EfficientNet-B0 Fine-Tuning & Ablation Experiments (Days 13–18)
- **Objectives:**
  - Unfreeze EfficientNet-B0 and optimize generalization across generators and compression levels.
- **Checklist:**
  - [ ] Train **EfficientNet-B0 Stage 2** (unfrozen backbone, differential LR: `1e-4` backbone / `1e-3` head, `CosineAnnealingLR`, mixed precision `torch.amp`).
  - [ ] Run **Ablation 1:** `Resize(224)` vs. `Crop(224)` preprocessing.
  - [ ] Run **Ablation 2:** Training *without* vs. *with* random JPEG compression augmentation (`Q=50..95`).
  - [ ] Tune decision threshold on the validation set (don't blindly assume `0.50` is optimal if precision/recall is skewed).
- **Deliverable:** Best fine-tuned `efficientnet_b0_best.pt` + ablation comparison table.

### Phase 5: Rigorous Testing, Cross-Generator & Explainability (Days 19–23)
- **Objectives:**
  - Stress-test the final model like a real forensic system—not just on clean validation images.
- **Checklist:**
  - [ ] **In-Distribution Test:** Overall Accuracy, Precision, Recall, F1, ROC-AUC, and per-generator breakdown (`ADM`, `BigGAN`, `GLIDE`, `SD1.5`, `VQDM`, `Wukong`).
  - [ ] **Unseen Generator (LOGO) Test:** Evaluate on the held-out generator (`Midjourney`) that the model never saw during training.
  - [ ] **JPEG Robustness Sweep:** Re-evaluate test set compressed at `Q=90`, `Q=70`, `Q=50`, `Q=30` and plot AUC degradation curve.
  - [ ] **Custom Wild Test Set:** Test on 50–100 modern images (DALL-E 3 / Flux / Midjourney v6 / team smartphone photos) to observe real-world failure modes.
  - [ ] **Explainability (Grad-CAM):** Generate heatmaps on True Positives, False Positives, and False Negatives to see *where* EfficientNet-B0 is looking.
- **Deliverable:** Complete evaluation report, plots (ROC curves, confusion matrices, Grad-CAM grids).

### Phase 6: Inference Script, Demo & Final Documentation (Days 24–28)
- **Objectives:**
  - Package the model into a clean prediction tool and finalize project documentation/presentation.
- **Checklist:**
  - [ ] Write `src/predict.py` CLI (takes an image path or folder, outputs `REAL` / `AI-GENERATED` + confidence probability).
  - [ ] Optional: Build a lightweight **Gradio** demo UI (runs directly in Kaggle or locally) allowing drag-and-drop image testing + Grad-CAM overlay.
  - [ ] Finalize project report/slides summarizing dataset findings, EfficientNet-B0 vs. ResNet results, and limitations.
- **Deliverable:** Working inference script/demo + final team presentation.

---

## 5. Technical Architecture & Implementation Blueprint

### 5.1 Recommended Repository Structure (`unfake/`)

```text
unfake/
├── PROJECT_GUIDE.md          # This guide & roadmap
├── README.md                 # Project overview & quickstart
├── requirements.txt          # PyTorch, torchvision, albumentations, timm/grad-cam, scikit-learn
├── .gitignore                # Ignore datasets/, checkpoints/*.pt, __pycache__, .ipynb_checkpoints
├── configs/
│   └── default.yaml          # Hyperparameters (model, lr, batch_size, seed, img_size)
├── notebooks/
│   ├── 01_eda_tiny_genimage.ipynb
│   ├── 02_train_kaggle.ipynb
│   └── 03_eval_and_gradcam.ipynb
└── src/
    ├── __init__.py
    ├── dataset.py            # Custom PyTorch Dataset & CSV split builder
    ├── transforms.py         # Crop-preserving + JPEG compression augmentations
    ├── models.py             # EfficientNet-B0 & ResNet factory + freeze/unfreeze helpers
    ├── train.py              # 2-stage training loop with AMP & early stopping
    ├── evaluate.py           # ROC-AUC, F1, per-generator metrics, JPEG stress test
    └── predict.py            # Single-image / folder inference script
```

### 5.2 Core Model Factory Pattern (`src/models.py`)

```python
import torch.nn as nn
from torchvision import models

def build_model(model_name: str = "efficientnet_b0", pretrained: bool = True, dropout: float = 0.3) -> nn.Module:
    """Create a binary classification backbone outputting a single logit (use with BCEWithLogitsLoss)."""
    if model_name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(in_features, 1),
        )
        return model

    if model_name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 1),
        )
        return model

    if model_name == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 1),
        )
        return model

    raise ValueError(f"Unsupported model: {model_name}")


def set_backbone_trainable(model: nn.Module, model_name: str, trainable: bool) -> None:
    """Freeze or unfreeze feature extractor while keeping the classifier head trainable."""
    for param in model.parameters():
        param.requires_grad = trainable

    head = model.classifier if model_name.startswith("efficientnet") else model.fc
    for param in head.parameters():
        param.requires_grad = True
```

### 5.3 Anti-Shortcut Transform Pipeline (`src/transforms.py`)

> **Why `albumentations`?** It supports fast `ImageCompression` (JPEG quality simulation) directly in the training pipeline—something `torchvision.transforms` lacks natively.

```python
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

def get_train_transforms(img_size: int = 224, use_jpeg_aug: bool = True) -> A.Compose:
    ops = [
        # Ensure images smaller than 224x224 (e.g., 128x128 BigGAN) are safely padded/resized up
        A.SmallestMaxSize(max_size=img_size, interpolation=cv2.INTER_BICUBIC),
        # Crop preserves native pixel noise better than global downscaling
        A.RandomCrop(height=img_size, width=img_size),
        A.HorizontalFlip(p=0.5),
    ]
    if use_jpeg_aug:
        ops.append(A.ImageCompression(quality_range=(50, 95), p=0.5))

    ops.extend([
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])
    return A.Compose(ops)


def get_eval_transforms(img_size: int = 224, jpeg_quality: int | None = None) -> A.Compose:
    ops = []
    if jpeg_quality is not None:
        ops.append(A.ImageCompression(quality_range=(jpeg_quality, jpeg_quality), p=1.0))

    ops.extend([
        A.SmallestMaxSize(max_size=img_size, interpolation=cv2.INTER_BICUBIC),
        A.CenterCrop(height=img_size, width=img_size),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])
    return A.Compose(ops)
```

> **Note:** Check your installed `albumentations` version in Kaggle (`pip show albumentations`). Older versions (`1.3.x`) use `quality_lower=50, quality_upper=95` instead of `quality_range=(50, 95)`.

### 5.4 Recommended Hyperparameters (Starting Config)

| Setting | Stage 1 (Head Warmup) | Stage 2 (Fine-Tuning) |
| :--- | :--- | :--- |
| **Epochs** | 2–3 | 8–12 (with Early Stopping, patience=3 on Val ROC-AUC) |
| **Optimizer** | `AdamW` (`weight_decay=1e-4`) | `AdamW` (`weight_decay=1e-4`) |
| **Learning Rate** | `1e-3` (head only) | Differential: `1e-4` (backbone), `5e-4` (head) |
| **Scheduler** | None / Constant | `CosineAnnealingLR` |
| **Batch Size** | `64` (with `torch.amp`) | `64` (drop to `32` if OOM on ResNet-50) |
| **Loss Function** | `nn.BCEWithLogitsLoss()` | `nn.BCEWithLogitsLoss()` |
| **Mixed Precision** | `torch.amp.autocast('cuda')` | `torch.amp.autocast('cuda')` |

---

## 6. Testing, Validation & Robustness Suite

Never judge an AI-image detector solely by one overall accuracy number. Run all **5 levels of verification**:

1. **Code & Pipeline Smoke Tests (CPU, < 2 mins)**
   - Verify `Dataset` handles grayscale (`L`) and alpha-channel (`RGBA`) images by converting everything cleanly via `.convert("RGB")`.
   - Assert train/val/test CSVs have **zero overlapping file paths**.
   - **1-Batch Overfit Test:** Train on 1 single batch (32 images) for 30 iterations; loss must approach `0.0` and accuracy must hit `100%`. If not, fix your labels/optimizer/loss before running full training.
2. **In-Distribution Test Set Metrics**
   - Report **ROC-AUC**, **Accuracy**, **Precision**, **Recall**, **F1-Score**, and **Confusion Matrix**.
   - Break down Accuracy/Recall **per generator** (`ADM`, `BigGAN`, `GLIDE`, `SD1.5`, `VQDM`, `Wukong`) to spot which generator is hardest to detect.
3. **Cross-Generator Generalization (Leave-One-Generator-Out / LOGO)**
   - Train without **Midjourney** (keep 0 Midjourney images in train/val), then test on **Midjourney vs. Real**.
   - *Why:* Proves your model actually learned general generative artifacts rather than memorizing one specific generator's fingerprint.
4. **Post-Processing Stress Test (Real-World Conditions)**
   - Run `evaluate.py` across compressed test sets (`Q=90`, `Q=70`, `Q=50`, `Q=30`) and downscaled versions (`0.75x`, `0.5x`) to measure how gracefully the model degrades on social-media-like images.
5. **Explainability & Error Analysis (Grad-CAM)**
   - Visualize Grad-CAM activation maps on 10 misclassified images (False Positives + False Negatives).
   - Check whether the model is focusing on genuine structural/textural artifacts or spurious background clues (e.g., plain skies, borders, or compression blocks).

---

## 7. Team Collaboration Workflow (Git + Kaggle)

### 7.1 Suggested Role Split (3–4 Team Members)
- **Member 1 (Data & EDA Lead):** Kaggle dataset setup, EDA notebook, deterministic CSV splits (including LOGO split), `dataset.py` & `transforms.py`.
- **Member 2 (Primary Model Lead):** `models.py`, `train.py`, EfficientNet-B0 2-stage training & hyperparameter tuning.
- **Member 3 (Baseline & Ablations Lead):** ResNet-18/50 baseline, Resize vs. Crop & JPEG-Augmentation ablation runs.
- **Member 4 (Evaluation & Demo Lead):** `evaluate.py`, JPEG stress tests, Grad-CAM explainability, `predict.py` / Gradio demo & final report.

*(For a 2–3 person team, combine Members 3 & 4 or rotate weekly.)*

### 7.2 Git Rules (Keep Repo Clean)
- **Never commit:** raw images, `.zip` files, or `.pt`/`.pth` model checkpoints (>10–50 MB). Add them to `.gitignore` and store weights on Kaggle / Google Drive / Hugging Face Hub.
- **Branch per task:** Create feature branches (`feat/eda`, `feat/data-pipeline`, `feat/efficientnet-train`, `feat/eval-gradcam`) and open Pull Requests into `main`.
- **Sync Kaggle ↔ GitHub:** Keep reusable Python code in `src/` on GitHub; import or clone your repo inside Kaggle Notebooks (`!git clone https://github.com/<your-org>/unfake.git`) so everyone runs the exact same codebase rather than copy-pasting diverging notebook cells.

### 7.3 Shared Experiment Log Template

Maintain a table (in an `EXPERIMENTS.md` file or shared sheet) for every Kaggle run:

| Run ID | Owner | Model | Dataset Split | Preprocessing | JPEG Aug | Epochs | Val ROC-AUC | Seen Test Acc / AUC | Unseen (Midjourney) AUC | Notes / Checkpoint |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `exp-01` | Member 3 | `resnet18` | `tiny-genimage` (LOGO) | Resize 224 | No | 10 | — | — | — | Baseline |
| `exp-02` | Member 2 | `efficientnet_b0` | `tiny-genimage` (LOGO) | Crop 224 | No | 3+10 | — | — | — | Stage 1 + Stage 2 |
| `exp-03` | Member 2 | `efficientnet_b0` | `tiny-genimage` (LOGO) | Crop 224 | Q=50–95 | 3+10 | — | — | — | Robustness run |
| `exp-04` | Member 3 | `resnet50` | `tiny-genimage` (LOGO) | Crop 224 | Q=50–95 | 3+10 | — | — | — | ResNet comparison |
