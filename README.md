# Berry Read

A small web app that estimates a blueberry's **width and top-bottom length (mm)** and **sweetness (°Brix)** from six photos of the same berry. The model runs entirely in the browser with [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/), so the site is plain static files and deploys to Vercel with no backend.

## How it works

1. The user captures (or uploads) six views of one berry: top, bottom and four sides.
2. For each photo the app finds the colour card and the berry beside it (a port of the training segmentation), then cuts a square crop centred on the berry. The crop side is 0.7865 × the card height, which reproduces the fixed 384 px crop used in training and keeps the berry's apparent size independent of camera distance.
3. Each crop is resized to the model input (160 px), run with 4-way flip/transpose test-time augmentation, and the six views are averaged.
4. The page shows the regressed Brix, width and top-bottom length, their class (Low/Medium/High sweetness, Small/Medium/Large size), the class-head probabilities, and the chance Brix is above 9.6 °Bx.

If a berry or card isn't found, the slot is flagged "check crop" and the app falls back to the expected position and scale.

### Capture setup (must match training)

Phone upright (portrait), light background, sample bag on the left, berry in the middle, colour card just to the right, all in the upper half of the frame. Same distance and lighting for all six shots.

## Why in-browser ONNX instead of a Python API on Vercel

Vercel serverless functions have a 250 MB unzipped bundle limit, and PyTorch alone is larger than that. Converting to ONNX and running it in the browser avoids the limit entirely, costs nothing per prediction, keeps photos on the user's device, and makes swapping models a matter of dropping in a new file. The 59 MB model is downloaded once and cached.

## Adding or switching models

Models are listed in [`public/models/registry.json`](public/models/registry.json). `default` picks the model shown on load; the footer has a selector, and `?model=<id>` in the URL selects one directly.

To add a new model trained with `finetune.py` (same multi-head layout):

```bash
pip install torch torchvision onnx onnxruntime
python scripts/export_onnx.py --ckpt path/to/model.pt --arch resnet50 --size 160 --out public/models/resnet50_v2.onnx
```

Then add an entry to `registry.json` (copy the VGG16 one) and update:

- `file`, `inputSize`, and `name`/`version`/`description`
- `targets`: mean/std used to z-score Brix and width in training (from `dataset.csv`; update when the dataset grows)
- `brixClasses.cuts`, `sizeClasses.cuts`, `brixSplit`: the bin cut points used in training
- `metrics`: shown in the footer
- set `"default"` to the new id when it should become the default

Each ONNX model takes `input` `[N,3,S,S]` (ImageNet-normalised RGB) and returns `brix3`, `size3`, `reg` (z-scored `[brix, width]`), `brix2` and optionally `height` (mm). A model with different output names can map them under `outputs`.

### Top-bottom head

The original fine-tune predicted width only. `scripts/fit_height_head.py` fits a ridge regression from the model's 512-d pooled features (per-berry mean over the six views) to the measured Top-Bottom mm, and `export_onnx.py --height-head` bakes it into the ONNX graph as a `height` output (mm). On the 14 berries held out from the backbone's training it has 0.32 mm mean error (predicting the average gives 0.92 mm). The fitted weights are in `models-src/`. When you retrain, refit it:

```bash
python scripts/fit_height_head.py --data ../blueberry-cv --ckpt model.pt --arch vgg16_bn --out models-src/new_height_head.npz
python scripts/export_onnx.py --ckpt model.pt --arch vgg16_bn --height-head models-src/new_height_head.npz --out public/models/new.onnx
```

A model without a `height` output still works; the top-bottom value is simply hidden.

## Running locally

```bash
cd public && python3 -m http.server 8000
```

## Layout

```
public/
  index.html, style.css, favicon.svg
  js/app.js          UI, model loading, inference, results
  js/preprocess.js   berry/card detection, cropping, tensors
  models/            registry.json + .onnx files
  vendor/            onnxruntime-web 1.20.1 (wasm build)
scripts/export_onnx.py, scripts/fit_height_head.py
models-src/          fitted head weights
results/             manuscript figures, tables and predictions (see results/README.md)
vercel.json          static output dir + COOP/COEP headers for multithreaded wasm
```
