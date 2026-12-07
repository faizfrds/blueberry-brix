# Notebooks

`figures_and_inference.ipynb` (ships with its outputs, so it can be read on GitHub without running it):

- **Part 1** regenerates every manuscript figure from the saved predictions and tables in `../results/manuscript/` (repo) or `..` (project files), using the package's own plotting scripts, and checks the regenerated tables and main figures against the originals. The figures are written to `output/`, which git ignores.
- **Part 2** goes through small-CNN inference step by step for test berry 41: raw HEIC photo → card and berry detection → card-scaled crop → preprocessing → layer-by-layer forward pass → de-standardised SSC, weight, height and width → TTA, 6-photo and 5-fold averaging. The result matches the saved test prediction to within 0.01. A `predict_berry()` function at the end runs the whole pipeline on any photos.

`assets/berry041/` holds the six original photos of berry 41. The five small-CNN fold checkpoints are `../results/manuscript/kfold_80_20_329/models/scnn_fold*/best.pt` (6 MB each).

Run it from this folder:

```bash
pip install torch torchvision pillow pillow-heif numpy pandas tabulate scipy matplotlib jupyter
jupyter nbconvert --to notebook --execute --inplace figures_and_inference.ipynb   # about 1 min on a CPU
```
