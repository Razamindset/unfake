# Unfake

Unfake checks a still image for signs of AI generation. It uses EfficientNet-B0 trained on Tiny GenImage. A higher score means the model found more evidence of AI generation in the center of the image. Even a strong score can be wrong, especially after editing or recompression. Never use it alone to establish authorship or accuse someone.

## Train on Kaggle

1. Import [Unfake.ipynb](notebooks/Unfake.ipynb) into a Kaggle notebook. Enable a GPU accelerator and Internet access.
2. Use **Add Input** to attach [Tiny GenImage](https://www.kaggle.com/datasets/yangsangtai/tiny-genimage).
3. Under **Add-ons → Secrets**, add `GITHUB_TOKEN` with read-only Contents access to this private repository and enable it for the notebook.
4. Choose **Save Version → Save & Run All**. Download the ZIP from the Output tab when the run finishes.

The notebook clones `main` into temporary storage, imports the training and evaluation functions, and reads the attached images from `/kaggle/input`. It uses one GPU and a batch size of 32. Checkpoints, reports and the run ZIP go to `/kaggle/working/runs/`.

## Run locally

Use Python 3.11 or newer in a virtual environment. From the repository root, run the following commands in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[train,test]"
python -m pytest -q
```

Point `data` at the folder containing the generator directories, including `imagenet_midjourney`. Each generator has real images in `nature/` or `real/` and generated images in `ai/`, `fake/` or `generated/`. Intermediate directories such as `train/` are fine.

```python
from unfake.train import train
from unfake.evaluate import evaluate

data = "datasets/tiny-genimage"
output = "checkpoints/run-01"
history = train(data, output, workers=0)
report = evaluate(data, output, workers=0, stress=True)
```

Use a new output directory for each training run. To repeat evaluation, call only `evaluate` with the existing run. The first training run downloads ImageNet weights.

| Module | Responsibility |
| --- | --- |
| [model.py](unfake/model.py) | EfficientNet-B0, one output logit and checkpoint loading |
| [dataset.py](unfake/dataset.py) | Class folders, stratified 75/15/10 split and Midjourney holdout |
| [images.py](unfake/images.py) | Native 224 × 224 crops, reflect padding, augmentation and ImageNet normalization |
| [train.py](unfake/train.py) | Three warmup epochs, up to ten fine-tuning epochs and early stopping on validation ROC-AUC |
| [evaluate.py](unfake/evaluate.py) | Test metrics by generator, confusion matrices and optional JPEG and five-crop checks |
| [api.py](unfake/api.py) | Upload page, model readiness and inference |

A run contains `splits.json`, `history.json`, the best weights, and after evaluation, `metrics.json` and per-image scores in split order. Evaluation checks the file lists against the saved split. Real is 0 and AI is 1. Metrics use a 0.5 cutoff. The app shows the continuous sigmoid score.

## Check an image

For inference alone, install with `python -m pip install -e .`. Place the native-crop Kaggle state dictionary at `checkpoints/efficientnet_b0_v3_native_best.pt`, or point `UNFAKE_CHECKPOINT` at the matching file from a new run.

```powershell
$env:UNFAKE_CHECKPOINT = "checkpoints/run-01/efficientnet_b0_v3_native_best.pt"
python -m uvicorn unfake.api:app
```

Skip the first line for the default path. Open [the upload page](http://127.0.0.1:8000). The server accepts one still JPEG, PNG or WebP up to 10 MiB, 20 megapixels and a 32:1 aspect ratio. It takes the center crop without resizing. Missing weights produce HTTP 503 on `GET /health` and `POST /predict`.

```powershell
curl.exe --data-binary "@photo.jpg" -H "Content-Type: image/jpeg" http://127.0.0.1:8000/predict
```

## How to serve it

**Start with one small web app.** Users can open a link on a phone or computer, select an image and review the score. A FastAPI process can serve the page and run the model once per request, with one copy of the weights in memory. This keeps the first release simple and gives future clients the same prediction endpoint.

1. **Local verification.** Check scores against Kaggle on small and large images. Measure false positives on real photos, ROC-AUC on seen generators and held-out Midjourney, and sensitivity to JPEG compression. Choose any decision threshold on validation data only.
2. **Private pilot.** Deploy one CPU container on a managed service such as Cloud Run. Mount a versioned checkpoint read-only. Require sign-in, use HTTPS, limit request size and rate, and disable request-body logging. Process uploads in memory. Test cold starts, peak memory and latency with concurrent requests.
3. **Public release.** Publish measured limitations, model version and retention policy. Monitor aggregate latency and error rates. Keep the previous container and matching weights for rollback. Add replicas or GPU inference only if measurements justify the cost.
