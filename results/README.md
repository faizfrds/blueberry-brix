# Results

Figures, tables, per-berry predictions and analysis scripts behind the blueberry SSC (°Brix) and size manuscript. This folder is not part of the web app: Vercel only serves `public/`.

Model weights (`*.pt`), raw photos, crops and the dataset zips are **not** in the repo. They are in the project's shared files (`blueberry-cv/retrain-280/` and `blueberry-cv/manuscript/`). Where a README below mentions a `.pt` file, that file was left out on purpose.

```
results/
  manuscript/                 main package, 70/10/20 split (196/28/56 berries)
    README.md                 headline results and how to read the baseline comparison
    methods.md                Materials and Methods draft ([confirm] marks lab details)
    test_set_audit.md         evidence the test set was not used for model selection
    tables/                   Tables 1-3 + S1 (CSV) and results_tables.md (formatted)
    figures/                  PNG (300 dpi) + PDF
    predictions/              per-berry predictions for every model, hyperparameters, logs
    code/                     scripts that produced the tables and figures
    split_75_20_5/            the same analysis rerun on a 75/20/5 split (210/56/14 berries)
    kfold_80_20/              80/20 split with 5-fold cross-validation on the 224 training berries (same 56 test berries)
  pilot-brix-metrics/         earlier Brix metrics for the 50-berry pilot model used by the demo app
```

## Which numbers are which

| Folder | Data | Model | Use |
|---|---|---|---|
| `manuscript/` | 280 berries, 70/10/20 split, test n = 56 | VGG16-BN retrained, seed 0 | Primary candidate for the paper |
| `manuscript/split_75_20_5/` | 280 berries, 75/20/5 split, test n = 14 | VGG16-BN retrained on that split | Alternative split. The paper split has not been chosen yet. |
| `manuscript/kfold_80_20/` | 280 berries, 80/20 split, 5-fold CV on 224 + test n = 56 (same test berries as 70/10/20) | 5 VGG16-BN fold models; test = their mean | Most precise estimate (CV over 224 berries). The paper split has not been chosen yet. |
| `pilot-brix-metrics/` | 50-berry pilot | VGG16-BN in the demo app | History only, not for the paper |

Every metric is per fruit: one prediction (mean over about 6 photos × 4 flips) against one measured value. 95% CIs are bootstrap over berries.

## Headline results, VGG16-BN, 70/10/20 split

Test set (n = 56), validation in brackets (n = 28):

| Trait | R² | MAE | RMSE |
|---|---|---|---|
| SSC (°Brix) | 0.46 [0.61] | 0.81 [0.70] | 1.06 [0.85] |
| Fresh weight (g) | 0.95 [0.96] | 0.15 [0.14] | 0.18 [0.15] |
| Height (mm) | 0.72 [0.66] | 0.46 [0.45] | 0.55 [0.56] |
| Width (mm) | 0.92 [0.92] | 0.49 [0.40] | 0.58 [0.50] |

Key finding from the baselines: CNN image features (fine-tuned VGG16-BN, a small CNN from scratch, or frozen VGG features) all beat handcrafted colour features for SSC, but fine-tuned VGG16-BN is not clearly better than the small CNN. For size, card-calibrated geometric features with ridge regression are as good or better. See `manuscript/README.md` for the full discussion `manuscript/split_75_20_5/README.md` for how the 75/20/5 rerun compares, and `manuscript/kfold_80_20/README.md` for the 5-fold cross-validation (VGG16-BN SSC R² 0.52 / MAE 0.83 °Brix over 224 CV berries, 0.50 / 0.78 on the 56 test berries).

## Figures

The same file names appear in `manuscript/figures/`, `manuscript/split_75_20_5/figures/` and `manuscript/kfold_80_20/figures/` (where the orange points are the 224 out-of-fold CV berries).

| File | What it shows |
|---|---|
| `fig_all_traits_pred_resid` | Main figure. Predicted vs measured (with 1:1 line) and residuals vs measured for SSC, weight, height and width, test and validation berries |
| `fig_all_traits_pred_resid_smallcnn329` (in `manuscript/figures/`) | The main figure for the tuned small CNN on 329 berries, 66 test berries; `_test_cv` adds the 263 CV berries. `fig_all_traits_pred_resid_vgg16bn280` is a clearly named copy of the VGG16-BN main figure, and `fig_all_traits_pred_resid_vgg16bn329` (+ `_test_cv`) is VGG16-BN on the 329-berry folds in the small CNN layout |
| `fig_brix_pred_resid` | SSC only. Shows the compression toward the mean (over-predicts low-SSC fruit, under-predicts high-SSC fruit) |
| `fig_weight_pred_resid`, `fig_height_pred_resid`, `fig_width_pred_resid` | The same panel for each size trait |
| `fig_sideA_pred_resid`, `fig_sideB_pred_resid` | The two individual width measurements (side A, side B) that are averaged into width |
| `fig_baseline_comparison_mae` | MAE with 95% CI for VGG16-BN and every baseline (training mean, colour/size-feature ridge, random forest, frozen-VGG ridge, small CNN), per trait |
| `pilot-brix-metrics/brix_measured_vs_predicted.png` | Pilot model: measured vs predicted Brix, fixed split (per berry and per photo) and pooled over 6 splits |

## Tables

| File | Contents |
|---|---|
| `table1_vgg16bn_performance.csv` | VGG16-BN R², MAE, RMSE with 95% CIs, test and validation, all 6 traits |
| `table2_baseline_comparison.csv` | VGG16-BN vs 5 baselines for SSC, weight, height and width |
| `table3_paired_bootstrap.csv` | Paired bootstrap MAE differences (baseline − VGG16-BN) with CIs |
| `tableS1_all_models_all_traits_with_CI.csv` | Every model × trait × set, with CIs |
| `results_tables.md` | Tables 1-3 formatted for the manuscript |

## Reproducing

The scripts in `manuscript/code/` expect the extracted `retrain-280/crops_280.tgz`, `labels_all.csv` and `split.json` (from the project's shared files) in the working directory. `split_75_20_5/make_split.py` draws the alternative split and `split_75_20_5/tables75.py` builds its tables; `kfold_80_20/code/` holds the fold script, the resumable training scripts and the aggregation, table and plot scripts for the cross-validation; the other scripts are shared with `../code/`. `pilot-brix-metrics/plot.py` redraws the pilot figure from the two CSVs next to it.
