# Small CNN, tuned, on 329 berries (80/20 split with 5-fold CV)

This folder repeats the `kfold_80_20/` design with berries 251–300 added (berry 287 has no photos). That makes 329 berries in total. The small CNN trained from scratch was retrained and tuned. VGG16-BN was retrained afterwards with its usual recipe (no tuning) on the same folds; see "VGG16-BN on 329 berries" below. The other packages are unchanged.

## Data

- **New berries:** 49 (251–300 without 287), harvest batch `8_10_Brix_251`, Brix measured on 10/7.
- **Photos:** 6 per berry, grouped by photo time, and checked against the handwritten bag number in each photo (all 49 match). Crops use the same colour-card scaling as before.
- **Labels:** `labels_329.csv`. Three new values are masked as implausible and left out of the metrics for that trait only:
  - berry 257, side B = 9.91 mm;
  - berry 293, height = 15.9 mm;
  - berry 294, height = 2.755 mm (the same number as its weight).

  Weights 18, 19, 28 and 29 stay masked, as before.

## Design

- **Test set (66 berries):**
  - the same 56 test berries as every earlier package;
  - plus 10 of the new berries (252, 253, 261, 263, 264, 272, 274, 281, 282, 286), chosen one per block of 5 after sorting the new berries by Brix.
- **Development set (263 berries):**
  - The original 224 keep their fold.
  - The other 39 new berries are spread across the 5 folds by Brix.
  - Each fold model trains on 210–211 berries and chooses its checkpoint on the remaining 52–53.
  - The folds are in `kfold_329.json`, made by `code/make_kfold329.py`.
- **Tuning:** a settings search on folds 1 and 2 only (105 validation berries). Four settings were tried, each trained for 60 epochs:

| Setting | CV Brix R² | CV Brix MAE | ΔMAE vs original (95% CI) | Overall selection score (lower is better) |
|---|---|---|---|---|
| Original (lr 1e-3, Brix loss weight 2, dropout 0.3) | 0.404 | 0.919 | n/a | **1.556** |
| Higher learning rate (3e-3) | 0.390 | 0.926 | +0.007 (−0.043 to 0.054) | 1.632 |
| Heavier Brix weight (4) | 0.404 | 0.936 | +0.016 (−0.018 to 0.051) | 1.568 |
| More regularisation (dropout 0.5, weight decay 1e-3) | 0.405 | 0.944 | +0.025 (−0.045 to 0.093) | 1.593 |

  - All four are within 0.02 Brix R² of each other, and every Brix difference is inside its CI. The original settings had the best overall score, so they were kept.
  - A fifth setting, 224 px input, was dropped. It takes twice as long, and the cloud machine restarted several times during the search.
  - Details are in `search/`.
- **Final model:** the original settings on all 5 folds. Best epochs were 38, 56, 36, 54 and 56 of 60. Folds 1 and 2 are the search runs themselves. **The test set was scored once, after the search was finished.**
- **Baselines:** the frozen-VGG ridge, feature ridge, random forest and training mean were refit on the same folds.

## Results: small CNN (95% bootstrap CI)

| Trait | Test, n = 66: R² / MAE | 5-fold CV, n = 263: R² / MAE | Per-fold CV R², mean ± SD |
|---|---|---|---|
| SSC (°Brix) | 0.40 (0.14 to 0.59) / 0.84 (0.66 to 1.03) | 0.46 (0.37 to 0.54) / 0.88 (0.79 to 0.97) | 0.46 ± 0.09 |
| Fresh weight (g) | 0.97 / 0.08 | 0.96 / 0.09 | 0.95 ± 0.04 |
| Height (mm) | 0.80 / 0.36 | 0.79 / 0.38 | 0.78 ± 0.06 |
| Width (mm) | 0.95 / 0.35 | 0.93 / 0.37 | 0.93 ± 0.02 |

The full tables, with every model, RMSE and paired comparisons, are in `tables/results_tables.md`. The figures in `figures/` use the same names as the other packages.

## VGG16-BN on 329 berries (added 2026-12-03)

VGG16-BN was retrained with the same recipe as `../kfold_80_20/`: ImageNet init, 30 epochs, seed 0, no tuning. It used the same 5 folds and was scored once on the same 66 test berries. Best epochs were 12, 22, 12, 30 and 30.

| Trait | VGG16-BN test, n = 66: R² / MAE | Small CNN test: R² / MAE | VGG16-BN 5-fold CV, n = 263: R² / MAE | Small CNN CV: R² / MAE |
|---|---|---|---|---|
| SSC (°Brix) | 0.47 (0.26 to 0.62) / 0.83 | 0.40 (0.14 to 0.59) / 0.84 | 0.50 (0.41 to 0.59) / 0.85 | 0.46 (0.37 to 0.54) / 0.88 |
| Fresh weight (g) | 0.97 / 0.11 | 0.97 / 0.08 | 0.91 / 0.16 | 0.96 / 0.09 |
| Height (mm) | 0.81 / 0.37 | 0.80 / 0.36 | 0.79 / 0.38 | 0.79 / 0.38 |
| Width (mm) | 0.95 / 0.38 | 0.95 / 0.35 | 0.89 / 0.49 | 0.93 / 0.37 |

- **SSC: VGG16-BN is slightly ahead in R², but it is not clearly better.**
  - MAE is essentially the same. The paired ΔMAE (VGG16-BN minus small CNN) is −0.01 °Brix on test (CI −0.08 to 0.06) and −0.03 on CV (CI −0.08 to 0.02).
  - The R² gap comes from VGG16-BN making fewer large errors (RMSE 1.07 vs 1.14 on test), not from smaller typical errors.
- **Size: the small CNN is better.** For weight it wins on both test and CV. For width it wins clearly on CV (ΔMAE 0.13 mm, CI 0.09 to 0.16).
- **Same berries:**
  - On the original 56 test berries, VGG16-BN scores R² 0.55 / MAE 0.74, against 0.50 / 0.78 for the 280-berry VGG16-BN. That is a small gain, within the noise of a 56-berry set.
  - On the 224 original development berries, both versions score the same (R² 0.52 / MAE 0.83).
  - VGG16-BN also struggles on the new batch: test R² 0.01 (n = 10), CV 0.41.
- **The overall conclusion is unchanged.** On 329 berries, fine-tuned VGG16-BN and the small CNN are statistically tied for SSC, and the small CNN is better or tied for size, with about a tenth of the weights. Every table and figure in `tables/` and `figures/` now includes VGG16-BN.

## Main figure for the small CNN (added 2026-12-07)

`../figures/fig_all_traits_pred_resid_smallcnn329.{png,pdf}` is the manuscript's main figure (predicted vs measured with 1:1 line, and residuals vs measured, for SSC, fresh weight, height and width) redrawn for this package's small CNN. It shows only the 66 test berries (the 5-fold mean prediction), in the same style as the VGG16-BN version. The VGG16-BN figure is unchanged at `../figures/fig_all_traits_pred_resid.*`, with an identical copy named `fig_all_traits_pred_resid_vgg16bn280.*`.

| Trait (test, n = 66) | R² / MAE / RMSE | Bias | 95% limits | Residual slope |
|---|---|---|---|---|
| SSC (°Brix) | 0.40 / 0.84 / 1.14 | +0.15 | ±2.24 | −0.57 |
| Fresh weight (g), n = 64 | 0.97 / 0.08 / 0.13 | −0.03 | ±0.24 | −0.10 |
| Height (mm) | 0.80 / 0.36 / 0.45 | −0.03 | ±0.88 | −0.18 |
| Width (mm) | 0.95 / 0.35 / 0.45 | −0.01 | ±0.88 | −0.12 |

- `fig_all_traits_pred_resid_smallcnn329_test_cv.*` adds the 263 out-of-fold CV berries (orange) behind the test berries, with the residual statistics pooled over all 329. It is the same data as `figures/fig_all_traits_pred_resid.*` in this folder, but with the test berries drawn on top so they are visible.
- Made by `code/plot_main_fig_smallcnn.py predictions ../figures`.
- **Matching VGG16-BN figures (added 2026-12-07):** `../figures/fig_all_traits_pred_resid_vgg16bn329.*` (66 test berries) and `..._vgg16bn329_test_cv.*` use the VGG16-BN predictions from this package's 5 folds (`predictions/vgg_test.csv`, `vgg_cv.csv`; no retraining). Made by `code/plot_main_fig_smallcnn.py predictions ../figures --model vgg`. The 280-berry VGG16-BN figure is unchanged.

| Trait (test, n = 66) | VGG16-BN R² / MAE | Bias | 95% limits | Residual slope |
|---|---|---|---|---|
| SSC (°Brix) | 0.47 / 0.83 | 0.00 | ±2.11 | −0.51 |
| Fresh weight (g), n = 64 | 0.97 / 0.11 | −0.10 | ±0.20 | −0.06 |
| Height (mm) | 0.81 / 0.37 | −0.13 | ±0.84 | −0.13 |
| Width (mm) | 0.95 / 0.38 | −0.24 | ±0.78 | −0.08 |

  VGG16-BN still under-predicts size slightly (width bias −0.24 mm, weight −0.10 g), where the small CNN's bias is about 0. Its SSC residual slope is a little less steep (−0.51 vs −0.57).

## How to read this

1. **The extra 49 berries did not make SSC prediction more accurate.** The fairest check uses the berries that both models were scored on:

| Same berries | 280-berry model R² / MAE | 329-berry model R² / MAE |
|---|---|---|
| Original 56 test berries | 0.45 / 0.78 | 0.47 / 0.77 |
| Original 224 development berries (CV) | 0.48 / 0.86 | 0.47 / 0.85 |

   The overall test number fell from about 0.45 to 0.40 only because the test set now includes 10 new berries.
2. **The new batch is harder to predict.**
   - Its Brix spread is wider: SD 1.6–1.8 against 1.45–1.54 for the original berries.
   - Its errors are larger: CV MAE 1.01 (n = 39, R² 0.42), and test MAE 1.25 (n = 10, R² −0.05).
   - There is no large bias in either set.
   - 10 test berries are too few to say much, but this batch is the weakest part of the data.
3. **Tuning didn't help either.** None of the four settings beat the original by more than noise. The small CNN looks limited by how much SSC information the fruit surface carries, not by its settings. This is the same ceiling of R² ≈ 0.5 seen with every learned model so far.
4. **Predictions are still compressed toward the mean.** The residual slope is −0.55, so the model over-predicts low-SSC fruit and under-predicts high-SSC fruit.
5. **Compared with the baselines (paired bootstrap):**
   - **SSC:**
     - The small CNN clearly beats the colour/shape feature ridge (CV ΔMAE 0.09 °Brix, CI 0.05 to 0.14; test 0.16, CI 0.05 to 0.26).
     - It clearly beats the random forest on CV (0.10, CI 0.06 to 0.15).
     - It ties with the frozen VGG16-BN features + ridge (CV −0.01, CI −0.07 to 0.05).
   - **Size:**
     - It is as good as or better than the frozen-VGG ridge for weight and width.
     - The card-calibrated feature ridge is still best for width (CV MAE 0.30 vs 0.37 mm).
6. **Test-set use:** the 66 test berries were not used for training, the settings search or checkpoint choice. The search used validation folds 1 and 2 only.
   - CV is slightly optimistic, because each fold also chose its own checkpoint, and folds 1 and 2 also chose the settings.
   - The test number is the unbiased one.

## Please check

- Berries 257 (side B 9.91 mm), 293 (height 15.9 mm) and 294 (height 2.755 mm) against the lab notebook. If the values are confirmed or corrected, I can unmask them and rescore. That takes minutes, not a retrain.
- Berry 104 (3.93 g), as noted in `../kfold_80_20/README.md`.

## Files

- `tables/`, `figures/`: same layout as `../kfold_80_20/`. Table 1 is the small CNN here, and the paired comparisons are baseline minus small CNN.
- `predictions/`: `<model>_cv.csv` (263 out-of-fold berries), `<model>_test.csv` (5-fold mean on 66 berries), `per_fold_metrics.csv` and `per_fold_summary.csv`.
- `models/scnn_fold1..5/`, `models/vgg_fold1..5/`: checkpoint (`best.pt`), args, log, normalisation stats and the per-fold predictions.
- `search/`: validation predictions and logs for each setting and fold, and `search_comparison.txt`.
- `code/`:
  - `train.py` (VGG16-BN, with NaN masking and resume), `vgg329.sh`;
  - `train_scratch.py`, with `--drop`, `--wbrix` and `--width` options and the NaN masking;
  - `make_kfold329.py`, `search.sh`, `final329.sh`, `post329.sh`, `cmp_search.py`, `agg_kfold.py`, `metrics.py`, `tables329.py`, `plotsKF.py`, `plot_main_fig_smallcnn.py`, `baselines_feat.py`, `frozen.py`.
