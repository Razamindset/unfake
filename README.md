# Unfake

Unfake trains EfficientNet-B0 to detect AI-generated images. It uses 224 × 224 crops at native resolution to preserve fine detail. A high score alone cannot establish how an image was made.

## Run the image checker

Extract `efficientnet_b0_v3_native_best.pt` from your Kaggle run ZIP into `checkpoints/` at the repository root. Use the best weights file. The larger `latest.pt` is for resuming training.

From the repository root, run

```sh
python -m pip install -e ".[web]"
python -m uvicorn unfake.api:app
```

Open [Unfake](http://127.0.0.1:8000). The page checks for missing weights automatically. Choose a still image and select **Analyze image**. The model uses the center crop and a 0.5 cutoff. Uploads stay in memory.

## Train on Kaggle

1. Import [Unfake.ipynb](notebooks/Unfake.ipynb) into Kaggle and select **GPU T4 �2** with Internet access.
2. Attach [Tiny GenImage](https://www.kaggle.com/datasets/yangsangtai/tiny-genimage) with **Add Input**.
3. Choose **Save Version → Save & Run All**. Download the run ZIP from the Output tab.

The notebook clones this public repository, uses all visible GPUs and saves the checkpoint with the best validation ROC-AUC. Each run under `/kaggle/working/runs/` includes the progress log, data split, training history, model weights, test scores and evaluation report.

The default batch is 128 images per GPU (256 total on two T4s), with four loader workers per active data loader. Reduce `per_gpu` to 64 if you run out of GPU memory. Five-crop evaluation automatically uses fewer images per batch. The progress bars show batch speed and estimated time remaining.

## Resume an interrupted run

After each validated epoch the trainer replaces `latest.pt` in the run folder. Set `resume_from` in the training cell to that file's path and rerun the cell. Keep the original dataset, total epoch count, warmup and global batch size. Training continues in a new output folder. A partial epoch is repeated.

Save `latest.pt` outside the Kaggle session before shutting it down. For a new session, attach it as an input and copy its path. The file includes the best weights, optimizer, scheduler, gradient scaler, history and early stopping state. Worker randomness and GPU operations can change the exact results after a restart. Older weights-only files cannot restore training state.

## How it works

- [dataset.py](src/unfake/dataset.py) splits the known generators into 75% training, 15% validation and 10% testing, stratified by generator and class. Midjourney stays separate for testing.
- [images.py](src/unfake/images.py) prepares random training crops and center crops for evaluation.
- [model.py](src/unfake/model.py) defines the binary classifier. Real images use label 0 and AI images use 1.
- [train.py](src/unfake/train.py) trains the classifier for three epochs, then fine-tunes the full model for up to ten epochs.
- [evaluate.py](src/unfake/evaluate.py) reports results by generator. Set `stress=False` in the notebook to skip JPEG and five-crop tests.

## Run tests locally

Use Python 3.11 or newer in a virtual environment. Tests use synthetic images and require no dataset download.

```sh
python -m pip install -e ".[web,test]"
python -m pytest -q
```
