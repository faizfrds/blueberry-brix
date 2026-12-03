# Is a small CNN enough for SSC (°Brix)? Architecture sweep and learning curve

Same 329 berries, the same 5 folds (`../kfold_329.json`, 263 development berries) and the same 66 test berries as `../README.md`. The three masked values (257 side B, 293 and 294 height) and the weight masks (18, 19, 28, 29) are unchanged.

## Bottom line

1. **No deeper pretrained network gives a meaningful SSC gain over the small CNN.**
   - Every network's MAE is within 0.03 °Brix of the small CNN, on both CV and test.
   - No paired MAE difference is significant.
   - On CV, every 95% CI rules out a gain larger than 0.08 °Brix. For the four non-VGG networks, the CIs rule out a gain larger than 0.04 °Brix, which is under 5% of the small CNN's error.
2. **VGG16-BN is the only network with a consistent edge, and it is small.**
   - Its MAE is 0.03 lower on CV and 0.01 lower on test, neither significant. It is lower in 4 of the 5 folds.
   - Its R² is higher by 0.04 on CV (CI −0.01 to 0.10) and by 0.08 on test (CI 0.005 to 0.15). It makes slightly fewer large errors: RMSE 1.07 against 1.14 on test.
   - It has 10× the parameters (14.7M against 1.5M) and is worse for size.
   - So the defensible wording is "no practically meaningful improvement", not "identical".
3. **The learning curve flattens, but it has not fully levelled off.**
   - MAE drops clearly from 25% to 50% of the data, then improves only slightly (by amounts within noise) from 50% to 100%.
   - A log fit gives about −0.04 °Brix per doubling of the training berries. Doubling the dataset (~420 training berries) would bring the small CNN to about 0.84 CV MAE. That is roughly VGG16-BN's level today.
   - More berries would help a little. They would not change the picture.

## 1. Architecture sweep (SSC)

Protocol: the VGG16-BN recipe for every ImageNet network (160 px input, 30 epochs, lr 1e-3 with backbone ×0.1, AdamW, one-cycle schedule, the same augmentation, the same 5-output regression head, the checkpoint chosen on the held-out fold). There was no tuning for any network, and seed 0 throughout. The small CNN is the tuned model from `../`. VGG16-BN comes from the manuscript rerun on these folds (`../models/vgg_fold*`). Test predictions are the mean of the 5 fold models.

| Model | Params | CV R² (95% CI) | CV MAE | Test R² (95% CI) | Test MAE | Test RMSE |
|---|---|---|---|---|---|---|
| **Small CNN (scratch)** | **1.5M** | **0.46 (0.37–0.54)** | **0.88** | **0.40 (0.15–0.58)** | **0.84** | **1.14** |
| AlexNet | 2.5M | 0.45 (0.35–0.53) | 0.89 | 0.40 (0.16–0.58) | 0.84 | 1.15 |
| EfficientNet-B0 | 4.0M | 0.45 (0.36–0.52) | 0.90 | 0.41 (0.18–0.57) | 0.85 | 1.13 |
| GoogLeNet | 5.6M | 0.46 (0.37–0.55) | 0.88 | 0.41 (0.19–0.58) | 0.83 | 1.13 |
| ResNet-18 | 11.2M | 0.47 (0.37–0.56) | 0.88 | 0.44 (0.21–0.61) | 0.82 | 1.10 |
| VGG16-BN | 14.7M | 0.50 (0.41–0.59) | 0.85 | 0.47 (0.26–0.62) | 0.83 | 1.07 |

Paired bootstrap against the small CNN (2,000 berry resamples, same berries). ΔMAE is the network minus the small CNN, so a negative value means the network is better. "Folds better" counts the CV folds where the network's MAE beat the small CNN's.

| Model | ΔMAE CV (95% CI) | ΔMAE test (95% CI) | ΔR² CV (95% CI) | ΔR² test (95% CI) | Folds better |
|---|---|---|---|---|---|
| AlexNet | +0.01 (−0.02 to 0.04) | 0.00 (−0.04 to 0.04) | −0.02 (−0.04 to 0.01) | 0.00 (−0.04 to 0.05) | 3/5 |
| EfficientNet-B0 | +0.03 (−0.01 to 0.07) | +0.01 (−0.05 to 0.06) | −0.02 (−0.05 to 0.02) | +0.01 (−0.04 to 0.07) | 1/5 |
| GoogLeNet | 0.00 (−0.04 to 0.04) | −0.01 (−0.07 to 0.05) | 0.00 (−0.04 to 0.04) | +0.01 (−0.06 to 0.09) | 3/5 |
| ResNet-18 | 0.00 (−0.04 to 0.04) | −0.02 (−0.08 to 0.04) | +0.01 (−0.03 to 0.05) | +0.04 (−0.02 to 0.11) | 2/5 |
| VGG16-BN | −0.03 (−0.08 to 0.02) | −0.01 (−0.08 to 0.06) | +0.04 (−0.01 to 0.10) | +0.08 (0.005 to 0.15) | 4/5 |

**Size traits (CV ΔMAE, same sign convention):**
- VGG16-BN and EfficientNet-B0 are worse than the small CNN for width (+0.13 and +0.07 mm) and for weight.
- ResNet-18 and AlexNet are slightly better for width (−0.05 and −0.04 mm).
- The card-calibrated feature ridge in `../` remains the best width model (CV MAE 0.30 mm, against 0.37 for the small CNN).
- Full numbers are in `arch_paired_vs_smallcnn.csv`.

Figures: `fig_arch_paired_dmae.{png,pdf}` is a forest plot of the paired ΔMAE. The grey band marks ±0.05 °Brix, only as a visual guide. `fig_arch_mae_vs_params.{png,pdf}` plots MAE against parameter count.

**Suggested wording for the paper:**
> Fine-tuned ImageNet backbones of 2.5–14.7 M parameters (AlexNet, EfficientNet-B0, GoogLeNet, ResNet-18, VGG16-BN) did not improve SSC prediction over a 1.5 M-parameter CNN trained from scratch. Paired differences in MAE were at most 0.03 °Brix and none were significant (5-fold CV, n = 263; held-out test, n = 66). Only VGG16-BN showed a small, consistent advantage in R² (+0.04 CV; +0.08 test, 95% CI 0.005–0.15), at ten times the parameter count.

## 2. Learning curve (small CNN, SSC)

- **Subsets:** the small CNN was trained on 25%, 50% and 75% of each fold's training berries. The subsets are nested (25% ⊂ 50% ⊂ 75%) and stratified by Brix, using blocks of 4 berries sorted by Brix with a fixed random rank inside each block. The 100% point is the existing tuned model.
- **Scoring:** each point is scored on the full held-out fold (CV, n = 263) and on the 66 test berries.
- **Epochs:** min(60/fraction, 120), that is 120, 120 and 80 epochs for 25/50/75%. This keeps the number of gradient updates close to the full-data run, so the small subsets are not undertrained. The 25% runs get half the updates.

| Training data | Berries per fold model | CV R² | CV MAE (95% CI) | Test R² | Test MAE (95% CI) |
|---|---|---|---|---|---|
| 25% | 53 | 0.39 | 0.95 (0.86–1.06) | 0.35 | 0.92 (0.74–1.10) |
| 50% | 106 | 0.44 | 0.90 (0.81–1.00) | 0.38 | 0.88 (0.70–1.07) |
| 75% | 158 | 0.45 | 0.90 (0.82–1.00) | 0.39 | 0.85 (0.68–1.05) |
| 100% | 210 | 0.46 | 0.88 (0.79–0.97) | 0.40 | 0.84 (0.65–1.03) |

Paired change in MAE between consecutive steps (same berries; negative means more data helped):

| Step | CV ΔMAE (95% CI) | Test ΔMAE (95% CI) |
|---|---|---|
| 25% → 50% | −0.05 (−0.10 to −0.01) | −0.04 (−0.08 to −0.01) |
| 50% → 75% | 0.00 (−0.04 to 0.04) | −0.03 (−0.06 to 0.01) |
| 75% → 100% | −0.03 (−0.06 to 0.00) | −0.01 (−0.04 to 0.03) |

**What the curve shows:**
- The curve has diminishing returns. Only the first doubling is significant.
- The log fit to CV MAE gives −0.036 °Brix per doubling, and predicts 0.84 at about 420 training berries (`learning_curve_logfit.json`).
- Even on that fit, the small CNN stays far above any useful precision. The training-mean MAE is 1.22.
- This fits a ceiling set mostly by how much SSC information the skin surface carries, with only a small data-limited part left.
- Figure: `fig_learning_curve_brix.{png,pdf}`. The dashed line marks VGG16-BN's CV MAE with all the data.

## Caveats

- **One seed per configuration.** Seed-to-seed variation in earlier work was about 0.05 MAE on test, the same size as most differences here. Paired bootstraps cover berry sampling, not training noise. That makes "no significant difference" conservative in the direction of finding no gain.
- **Tuning.** The ImageNet networks used the VGG recipe untuned, while the small CNN had a 4-setting search on folds 1–2. That search found nothing better than the original settings, so this is unlikely to drive the result.
- **The learning curve uses one subsample per fraction per fold.** Averaging over 5 folds smooths it, but the 50% and 75% points are within noise of each other.

## Files

- `arch_metrics.csv`: R², MAE and RMSE with CIs for every model, set and trait.
- `arch_paired_vs_smallcnn.csv`: paired ΔMAE and ΔR² against the small CNN.
- `arch_per_fold_brix.csv`: Brix MAE and R² per fold (CV fold, and each single-fold model on test).
- `learning_curve_brix.csv`, `learning_curve_paired_steps.csv`, `learning_curve_logfit.json`.
- `summary.json`: parameter counts and fold wins.
- `runs/<arch>_f<k>/`, `runs/lc_scnn_<frac>_f<k>/`: args, logs, per-fold val/test predictions and the training split used. Checkpoints were not copied, to save space.
- `code/`:
  - `train.py`: `../code/train_scratch.py` plus `--frac`/`--fseed` subsampling, GoogLeNet/AlexNet heads and parameter counting;
  - `chain.sh`: the exact runs;
  - `analysis.py`, `plots.py`.
