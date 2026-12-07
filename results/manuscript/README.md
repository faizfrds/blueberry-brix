# Manuscript package: blueberry SSC and size from images

All results use the **280-berry dataset** (berries 1–250 and 301–330; split of 196 train / 28 validation / 56 test berries, `retrain-280/split.json`) and the **retrained VGG16-BN, seed 0** (`retrain-280/vgg16_bn_280_best.pt`, 23 Nov 2026). This is not the 50-berry pilot model the demo app uses. Every metric is per fruit: one prediction (the average over ~6 photos × 4 flips) against one reference value.

| File | What it is |
|---|---|
| `methods.md` | Materials and Methods draft. Items marked **[confirm]** need lab details. |
| `test_set_audit.md` | Check that the test set was not used for model selection, with suggested wording |
| `tables/results_tables.md` | Tables 1–3, formatted |
| `tables/table1_vgg16bn_performance.csv` | VGG16-BN R², MAE and RMSE with 95% CIs, test and validation, all 6 traits |
| `tables/table2_baseline_comparison.csv` | VGG16-BN vs 5 baselines (SSC, weight, height, width) |
| `tables/table3_paired_bootstrap.csv` | Paired MAE differences vs VGG16-BN with CIs |
| `tables/tableS1_all_models_all_traits_with_CI.csv` | Every model × trait × set, with CIs |
| `figures/fig_all_traits_pred_resid.*` | Main figure: predicted vs measured + residuals, 4 traits (PNG 300 dpi + PDF) |
| `figures/fig_all_traits_pred_resid_vgg16bn280.*` | Identical copy of the figure above, named so it is clearly the VGG16-BN (280 berries, 56 test) version |
| `figures/fig_all_traits_pred_resid_smallcnn329.*` | **Same main figure for the tuned small CNN on 329 berries**, 66 test berries only (5-fold mean). Made by `kfold_80_20_329/code/plot_main_fig_smallcnn.py` |
| `figures/fig_all_traits_pred_resid_smallcnn329_test_cv.*` | The small CNN figure with the 263 out-of-fold CV berries added behind the test berries |
| `figures/fig_all_traits_pred_resid_vgg16bn329.*`, `..._vgg16bn329_test_cv.*` | The same two figures for VGG16-BN retrained on the 329-berry folds (2026-12-03 run), for a side-by-side comparison. Made by the same script with `--model vgg` |
| `figures/fig_<trait>_pred_resid.*` | The same figure for each trait on its own, including side A and side B |
| `figures/fig_baseline_comparison_mae.*` | MAE with 95% CI for every model |
| `predictions/` | Per-berry predictions for every model, hyperparameters, small-CNN log |
| `code/` | Scripts. They expect the extracted `retrain-280/crops_280.tgz`, `labels_all.csv` and `split.json` in the working directory. |

## Headline results (test set, n = 56; validation in brackets, n = 28)

| Trait | R² | MAE | RMSE |
|---|---|---|---|
| SSC (°Brix) | 0.46 [0.61] | 0.81 [0.70] | 1.06 [0.85] |
| Fresh weight (g) | 0.95 [0.96] | 0.15 [0.14] | 0.18 [0.15] |
| Height (mm) | 0.72 [0.66] | 0.46 [0.45] | 0.55 [0.56] |
| Width (mm) | 0.92 [0.92] | 0.49 [0.40] | 0.58 [0.50] |

## What the baseline comparison actually shows (please read before writing the discussion)

The data do **not** support a general claim that fine-tuned VGG16-BN beats simpler models.

- **SSC:** VGG16-BN has the best point estimates (test R² 0.46 vs 0.42 for the small CNN and the frozen-feature ridge, 0.38 for the random forest, 0.27 for the colour-feature ridge). The only baselines it clearly beats are the training mean and, narrowly, the handcrafted-feature ridge (test ΔMAE 0.14 °Brix, CI 0.00 to 0.27; validation 0.20, CI 0.04 to 0.36). The differences from the small CNN (0.01), the frozen VGG features (0.05) and the random forest (0.07) are within noise.
- **Learned image features vs handcrafted colour features for SSC:** all three CNN-based models (fine-tuned, from scratch, frozen) beat the colour-feature ridge on SSC. That supports "learned image features capture SSC-related cues beyond simple colour statistics". It does not support "ImageNet fine-tuning specifically is needed".
- **Size traits:** VGG16-BN is significantly **worse** than the small CNN and the handcrafted ridge for weight, height and width on test (e.g. width MAE 0.49 vs 0.25 mm for the ridge and 0.36 mm for the small CNN). The main cause is a systematic under-prediction by VGG16-BN on both splits: bias −0.35 mm width, −0.12 g weight and −0.28 mm height on test, against ≈0 for the small CNN. A card-calibrated area measurement is already an excellent size predictor (r = 0.96 with width).
- The small CNN is a single training seed and should be confirmed with a second seed before it is reported as definitive. VGG16-BN's second seed (`retrain-280/seed1/`) was slightly worse than seed 0 (test SSC R² 0.40, width MAE 0.58 mm).

**Suggested framing:** the image model predicts SSC with moderate accuracy (R² 0.46, MAE 0.81 °Brix on unseen fruit), better than colour-statistic models. Fruit size is predicted with high accuracy by every approach, and simple card-calibrated geometric features are sufficient for size. Predictions of SSC are compressed toward the mean (residual slope −0.42 on measured SSC), so the model over-estimates low-SSC fruit and under-estimates high-SSC fruit.

## Other notes for the paper

- Test-set use: see `test_set_audit.md`. Checkpoint selection used validation only. The backbone and hyperparameters came from the 50-berry pilot, which overlaps 10 current test berries. Excluding them leaves MAE unchanged.
- Validation metrics are slightly optimistic, because validation chose the epoch. Report test as primary.
- Four weights (berries 18/19, 28/29) look transposed and were excluded. Please confirm these against the lab notebook.
