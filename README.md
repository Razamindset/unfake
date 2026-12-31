# Unfake

Unfake trains EfficientNet-B0 to detect AI-generated images. It uses 224 × 224 crops at native resolution to preserve fine detail. A high score alone cannot establish how an image was made.

## Run the image checker

[Try Unfake in your browser](https://razamindset.github.io/unfake/) or run the Python app locally.

Extract `efficientnet_b0_v3_native_best.pt` from your Kaggle run ZIP into `checkpoints/` at the repository root. Use the best weights file. The larger `latest.pt` is for resuming training.

From the repository root, run

```sh
python -m pip install -e ".[web]"
python -m uvicorn unfake.api:app
```

Open [Unfake](http://127.0.0.1:8000). The page checks for missing weights automatically. Choose a still image and select **Analyze image**. Each crop votes AI for scores of 0.5 or higher and real otherwise. The majority determines the verdict. Ties are inconclusive. Uploads stay in memory.

### Explore the heatmap

The vote percentages count crops equally. The average AI score is the mean of all crop scores and can disagree with the majority. The heatmap averages scores from overlapping 224 × 224 crops at each location. Red indicates higher scores and blue indicates lower ones. Adjust opacity or select **Show highest crop** to inspect the strongest individual response.

The scan uses at most 100 windows. When the long side exceeds 1,800 pixels, voting and the map use the same smaller copy. Images that fit inside one crop receive one vote. A high regional score does not establish that an edit occurred. The model has not been validated against pixel-level edit masks.

The center prediction uses a separate 224 × 224 crop from the original image, matching the center-crop evaluation. It uses the same 0.5 cutoff. It never adds a vote or breaks a tie.

Both forms of `POST /predict` return `verdict` (ai, real or inconclusive), `ai_score` (mean), `ai_votes`, `real_votes`, `center_verdict` and `center_score`. Add `?heatmap=true` to include the grid.

### Evaluation on Tiny GenImage

These results cover center-crop and five-crop evaluation. Majority voting has not been benchmarked on this dataset.

| Test set | Images | Accuracy | ROC-AUC | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Six familiar generators | 3,000 | 94.63% | 0.9876 | 93.28% | 96.20% |
| Midjourney, center | 5,000 | 83.12% | 0.9219 | 90.67% | 73.84% |
| Midjourney, five crops | 5,000 | 83.38% | 0.9571 | 93.71% | 71.56% |

The [Kaggle run](https://www.kaggle.com/code/razamindset/unfake-training) held out Midjourney. These metrics measure image classification. The five-crop test averages the corners and center into one score, separately from the sliding-window visualization.

## Train on Kaggle

1. Import [Unfake.ipynb](notebooks/Unfake.ipynb) into Kaggle and select **GPU T4 ×2** with Internet access.
2. Attach [Tiny GenImage](https://www.kaggle.com/datasets/yangsangtai/tiny-genimage) with **Add Input**.
3. Choose **Save Version → Save & Run All**. Download the run ZIP from the Output tab.

The notebook clones this public repository, uses all visible GPUs and saves the checkpoint with the best validation ROC-AUC. Each run under `/kaggle/working/runs/` includes the progress log, data split, training history, model weights, test scores and evaluation report.

The default batch is 128 images per GPU (256 total on two T4s), with four loader workers per active data loader. Reduce `per_gpu` to 64 if you run out of GPU memory. Five-crop evaluation automatically uses fewer images per batch. The progress bars show batch speed and estimated time remaining.

## Resume an interrupted run

After each validated epoch the trainer replaces `latest.pt` in the run folder. Set `resume_from` in the training cell to that file's path and rerun the cell. Keep the original dataset, total epoch count, warmup and global batch size. Training continues in a new output folder. A partial epoch is repeated.

Save `latest.pt` outside the Kaggle session before shutting it down. For a new session, attach it as an input and copy its path. The file includes the best weights, optimizer, scheduler, gradient scaler, history and early stopping state. Worker randomness and GPU operations can change the exact results after a restart. Older weights-only files cannot restore training state.

## How it works

- [dataset.py](src/dataset.py) splits the known generators into 75% training, 15% validation and 10% testing, stratified by generator and class. Midjourney stays separate for testing.
- [images.py](src/images.py) prepares random training crops and center crops for evaluation.
- [model.py](src/model.py) defines the binary classifier. Real images use label 0 and AI images use 1.
- [train.py](src/train.py) trains the classifier for three epochs, then fine-tunes the full model for up to ten epochs.
- [evaluate.py](src/evaluate.py) reports results by generator. Set `stress=False` in the notebook to skip JPEG and five-crop tests.
- [heatmap.py](src/heatmap.py) scores overlapping regions for the optional map.
- [api.py](src/api.py) serves the interface and accepts raw image bytes at `POST /predict?heatmap=true`.

## Run tests locally

Use Python 3.11 or newer in a virtual environment. Tests use synthetic images and require no dataset download.

```sh
python -m pip install -e ".[web,test]"
python -m pytest -q
```
