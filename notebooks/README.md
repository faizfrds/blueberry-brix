# Notebooks

`figures_and_inference.ipynb` (ships with its outputs, so it can be read on GitHub without running it):

- **Part 1** draws every manuscript figure with matplotlib inside the notebook cells, straight from the prediction CSVs and result tables: the main small-CNN figure, per-trait figures, baseline comparison and Tables 1–3, architecture sweep and learning curve, classification confusion matrices, VGG16-BN comparisons (the 280-berry original and the 329-berry figures matching the small CNN layout, test and test + CV), the workflow figure, and (section 1.9) the 329-berry figure set in a 2 × 2 layout (A SSC, B weight / C height, D width): MAE of every model for test vs 5-fold CV, small CNN and VGG16-BN measured vs predicted + residuals, and the small-CNN learning curve for all four traits. The plotting code is the package scripts' code, moved into the cells. The notebook checks that the main figures match the manuscript PNGs pixel for pixel and that the tables are identical. Figures are saved to `output/` (PNG 300 dpi + PDF), which git ignores. The TikZ architecture figure is LaTeX, so it is only displayed.
- **Part 2** goes through small-CNN inference step by step for test berry 41: raw HEIC photo → card and berry detection → card-scaled crop → preprocessing → layer-by-layer forward pass → de-standardised SSC, weight, height and width → TTA, 6-photo and 5-fold averaging. The result matches the saved test prediction to within 0.01. A `predict_berry()` function at the end runs the whole pipeline on any photos.

`assets/berry041/` holds the six original photos of berry 41. The five small-CNN fold checkpoints are `../results/manuscript/kfold_80_20_329/models/scnn_fold*/best.pt` (6 MB each).

Run it from this folder:

```bash
pip install torch torchvision pillow pillow-heif numpy pandas scipy matplotlib jupyter
jupyter nbconvert --to notebook --execute --inplace figures_and_inference.ipynb   # about 1 min on a CPU
```
