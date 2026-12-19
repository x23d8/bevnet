# bevnet_training

Standalone repo to train **BEVNet** on WaveTrack with its original recipe (`train_bev.py` of the
`wavetrack_lite.pt` checkpoint). BEVNet is a variant of MVDet designed to train and run on a laptop.
This repo only trains: the demo repo (`multiview-pedestrian-detection`) loads the `.pt` files it produces.

```
train.py              trainer (BEVNet only)
train_bevnet.ipynb    Kaggle notebook (GPU T4 x2): drop60 / full / full100, 40 epochs
bevnet/
  model.py resnet.py  BEVNet (same parameter names as the demo's multiview_detector/models/bevnet.py)
  calib.py projection.py subset_data.py   calibration, BEV grid, camera sampling grids, Image_subsets
  labels.py           annotations, chronological split, random label removal, BEV / head-foot targets
  losses.py heatmap.py metrics.py image.py frame_cache.py
```

## Kaggle

1. Push this repo to GitHub (public) and set `REPO_URL` / `BRANCH` in the notebook's first code cell
   (or attach the code itself as a Kaggle dataset input).
2. Upload WaveTrack as a Kaggle dataset (`calibrations/`, `Image_subsets/`, `annotations_positions/`; no videos needed)
   and add it as input; the notebook finds it.
3. Accelerator GPU T4 x2, Internet On, Save & Run All. Download `bevnet_e40.zip` from the output.

## Local

Needs PyTorch, torchvision, OpenCV and NumPy (the demo's `mvpd` conda env works).

```sh
python train.py --dataset <WaveTrack> --cache-dir <SSD folder> --train-ratio 0.8 --out runs/bevnet_full_e40.pt
python train.py --dataset <WaveTrack> --cache-dir <SSD folder> --train-ratio 0.8 --drop-ratio 60 --out runs/bevnet_drop60_e40.pt
python train.py --dataset <WaveTrack> --cache-dir <SSD folder> --train-ratio 1.0 --out runs/bevnet_full100_e40.pt
```

Recipe: 960x544, batch 2, 40 epochs, AdamW 3e-4 (backbone x0.25), OneCycle, AMP, focal loss sigma 0.10 m,
head/foot aux x1, seed 0, threshold 0.4. `--train-ratio 0.8`: first 80 % of labelled frames train, last 20 % test
(full labels). `--drop-ratio 60` removes 60 % of the people of every train frame (seed 1). `--train-ratio 1.0` trains
on every labelled frame, no test. The weights are saved after the final epoch; test scores are logged every 5 epochs
for monitoring only. Each run writes `<out>.pt`, `.log`, `.split.json` and `.run.json`.

To use a checkpoint in the demo, copy the `.pt` into the demo repo's `checkpoints/` folder.

Verified: on the same data and seed, `train.py` gives the same losses and bit-identical weights as the demo
project's `training/train_lite.py --arch bevnet` (branch `lite-trainer`).
