# 80/20 split with 5-fold cross-validation

The same analysis as the parent `manuscript/` package, redone as an 80/20 train/test split with 5-fold cross-validation (CV) inside the training 80%. The parent package and `split_75_20_5/` are unchanged.

## Design

- **Test set (20%, 56 berries):** the same 56 test berries as the original 70/10/20 split (`retrain-280/split.json`). That keeps the results directly comparable with the parent package and with the test-set audit. No model saw these berries during training or selection.
- **Development set (80%, 224 berries):** the original training and validation berries together. They are split into 5 folds of 44 or 45 berries, stratified by harvest batch and Brix: sorted by batch and Brix, cut into blocks of 5, and one berry per block assigned to each fold at random (seed 0). The folds are in `kfold_80_20.json` (also in `retrain-280/`), and the script is `code/make_kfold.py`.
- **Training:** for each fold k, a model is trained on the other four folds (179–180 berries, about 1,075 photos) and its checkpoint is chosen on fold k. The recipe is identical to the parent package:
  - VGG16-BN: ImageNet init, 30 epochs, seed 0.
  - Small CNN: 60 epochs.
  - Feature ridge, random forest and frozen-VGG ridge: hyperparameters by an inner 5-fold CV on the four training folds.
- **What is reported:**
  - **5-fold CV (n = 224):** out-of-fold predictions. Every development berry is predicted once, by the model that did not train on it. Because that same fold also chose the checkpoint, CV is slightly optimistic for VGG16-BN and the small CNN (not for the feature models).
  - **Test (n = 56):** the mean prediction of the 5 fold models (a 5-model ensemble), scored once.
  - **Per fold:** mean ± SD over the 5 folds (`predictions/per_fold_summary.csv`). `test_single` is each single fold model on the test set.
- **Masked weights:** 18 and 19 are in test and 28 and 29 in development, so weight n is 54 and 222.

## VGG16-BN results (95% bootstrap CI)

| Trait | Test, n = 56: R² / MAE | 5-fold CV, n = 224: R² / MAE | Per-fold CV R², mean ± SD | Old 70/10/20 test: R² / MAE |
|---|---|---|---|---|
| SSC (°Brix) | 0.50 (0.28 to 0.65) / 0.78 (0.61 to 0.95) | 0.52 (0.43 to 0.59) / 0.83 (0.74 to 0.91) | 0.52 ± 0.10 | 0.46 / 0.81 |
| Fresh weight (g) | 0.98 / 0.08 | 0.95 / 0.11 | 0.94 ± 0.05 | 0.95 / 0.15 |
| Height (mm) | 0.81 / 0.38 | 0.78 / 0.38 | 0.78 ± 0.05 | 0.72 / 0.46 |
| Width (mm) | 0.96 / 0.33 | 0.92 / 0.38 | 0.92 ± 0.03 | 0.92 / 0.49 |

Full tables, with every model, side A and side B, RMSE and paired comparisons, are in `tables/results_tables.md`. The figures are in `figures/`, under the same names as the parent package. The orange points in the figures are now the 224 out-of-fold CV berries.

## How to read this

1. **Main estimate:** SSC R² is about 0.5 and MAE about 0.8 °Brix. Test (0.50 / 0.78) and CV (0.52 / 0.83) agree. The CV estimate covers 224 berries, so its CI (0.43 to 0.59) is much narrower than any single test set. Fold-to-fold SD in SSC R² is 0.10, which shows how much one small held-out set can move the number. It explains the jumps between the earlier splits (0.46 on 70/10/20, 0.67 on the 14-berry 75/20/5 test).
2. **Predictions are still compressed toward the mean.** The SSC residual slope is −0.49, so the model over-predicts low-SSC fruit and under-predicts high-SSC fruit.
3. **Size:** accurate (width R² 0.92–0.96, weight 0.95–0.98). A small under-prediction remains: width −0.14 to −0.17 mm, height −0.15 mm and weight −0.06 g. This is smaller than in the original single run (−0.35 mm width).
4. **Baselines:** the 224-berry CV gives the tightest comparison so far.
   - **SSC:**
     - VGG16-BN is clearly better than the handcrafted-feature models: CV ΔMAE vs ridge 0.12 °Brix (CI 0.06 to 0.18), vs random forest 0.14 (0.08 to 0.20); test vs ridge 0.14 (0.01 to 0.28).
     - It is **not** clearly better than the small CNN from scratch (CV ΔMAE 0.03, CI −0.01 to 0.07; test 0.01) or the frozen VGG features + ridge (CV 0.05, CI −0.01 to 0.11).
   - **Size:**
     - The small CNN beats VGG16-BN on CV for weight, height and width.
     - The card-calibrated feature ridge is best for width on both CV (MAE 0.27 vs 0.38 mm) and test (0.24 vs 0.33 mm).
   - **The conclusion is the same as before, now with more data behind it.** Learned image features beat colour statistics for SSC. ImageNet fine-tuning adds little over a small CNN, and simple geometric features are enough for size.
5. **Test-set use:** the test berries are the same as in the parent package, so `../test_set_audit.md` applies unchanged. Only validation folds chose checkpoints, and the test set was predicted once, after all 5 folds had finished.

## Data check worth doing

Berry 104 has a weight of 3.93 g for 19.5 mm width and 12.3 mm height. Every model under-predicts it by about 1.2 g, and the 15 berries of similar size (width 19–20 mm, height 11.8–12.7 mm) weigh 2.9–3.3 g (median 3.1 g). Like 18/19 and 28/29, it may be a recording error. Please check it against the lab notebook. It is still included in all the numbers above.

## Methods text, if this design is adopted

> The 280 fruit were split at the fruit level into a development set (224 fruit, 80%) and a held-out test set (56 fruit, 20%), stratified by harvest batch and SSC. Because the dataset is small, models were developed with 5-fold cross-validation on the development set: the 224 fruit were divided into five folds stratified by harvest batch and SSC, and for each fold a model was trained on the remaining four folds (179–180 fruit) and its checkpoint was selected on the held-out fold. We report cross-validated performance from the out-of-fold predictions (each development fruit predicted once, by the model that did not see it) and test performance from the mean prediction of the five fold models. The test fruit were not used for training, checkpoint selection or hyperparameter choice. Baseline models were evaluated with the same folds; their hyperparameters were chosen by an inner 5-fold cross-validation within each training portion.

In `methods.md`, also change:

- The data partitioning paragraph (replace it with the text above).
- "196 training fruit" (now "the training folds").
- The model selection paragraph (checkpoint chosen on the held-out fold; the test prediction is the 5-model mean).

The architecture, training, augmentation and metrics text is unchanged.

## Files

- `tables/`, `figures/`: same layout as the parent package. "5-fold CV" replaces "Validation".
- `predictions/`:
  - `<model>_cv.csv`: out-of-fold predictions, 224 berries.
  - `<model>_test.csv`: 5-fold ensemble on the test set.
  - `per_fold_metrics.csv`, `per_fold_summary.csv`.
- `models/vgg_fold1..5/`, `models/scnn_fold1..5/`: checkpoint (`best.pt`), args, training log, normalisation stats and the per-fold predictions. Best epochs: VGG 22/16/26/12/26 of 30, small CNN 52/58/60/58/60 of 60.
- `code/`:
  - `make_kfold.py`: the folds.
  - `train.py`, `train_scratch.py`: the parent scripts plus per-epoch checkpoint/resume, added because the cloud machine restarted twice during training. Fold 1 of VGG was restarted from scratch, and nothing else was interrupted mid-fold.
  - `agg_kfold.py`: out-of-fold and ensemble aggregation.
  - `tablesKF.py`, `plotsKF.py`.
  - `chain_kfold2.sh`: the run order.
  - `metrics.py`, `features.py`, `baselines_feat.py`, `frozen.py`: in `../code/`.
