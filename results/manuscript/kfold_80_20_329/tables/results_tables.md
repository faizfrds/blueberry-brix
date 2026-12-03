# Results tables

## Table 1. Small CNN trained from scratch (tuned), per-fruit performance

| Set       | Trait                |   n | R² (95% CI)         | MAE (95% CI)        | RMSE (95% CI)       |
|:----------|:---------------------|----:|:--------------------|:--------------------|:--------------------|
| Test      | SSC (°Brix)          |  66 | 0.40 (0.14 to 0.59) | 0.84 (0.66 to 1.03) | 1.14 (0.90 to 1.38) |
| Test      | Fresh weight (g)     |  64 | 0.97 (0.96 to 0.99) | 0.08 (0.05 to 0.10) | 0.13 (0.08 to 0.17) |
| Test      | Height (mm)          |  66 | 0.80 (0.68 to 0.87) | 0.36 (0.30 to 0.43) | 0.45 (0.37 to 0.53) |
| Test      | Side A diameter (mm) |  66 | 0.93 (0.90 to 0.95) | 0.41 (0.33 to 0.49) | 0.53 (0.45 to 0.61) |
| Test      | Side B diameter (mm) |  66 | 0.93 (0.91 to 0.95) | 0.39 (0.32 to 0.48) | 0.52 (0.42 to 0.62) |
| Test      | Width (mm)           |  66 | 0.95 (0.93 to 0.97) | 0.35 (0.29 to 0.42) | 0.45 (0.36 to 0.53) |
| 5-fold CV | SSC (°Brix)          | 263 | 0.46 (0.37 to 0.54) | 0.88 (0.79 to 0.97) | 1.16 (1.03 to 1.30) |
| 5-fold CV | Fresh weight (g)     | 261 | 0.96 (0.93 to 0.98) | 0.09 (0.08 to 0.11) | 0.15 (0.11 to 0.19) |
| 5-fold CV | Height (mm)          | 261 | 0.79 (0.73 to 0.83) | 0.38 (0.34 to 0.41) | 0.47 (0.43 to 0.52) |
| 5-fold CV | Side A diameter (mm) | 263 | 0.90 (0.86 to 0.92) | 0.47 (0.42 to 0.51) | 0.60 (0.52 to 0.67) |
| 5-fold CV | Side B diameter (mm) | 262 | 0.92 (0.89 to 0.93) | 0.43 (0.39 to 0.47) | 0.54 (0.49 to 0.59) |
| 5-fold CV | Width (mm)           | 262 | 0.93 (0.91 to 0.95) | 0.37 (0.33 to 0.40) | 0.47 (0.42 to 0.53) |

95% CIs from 2,000 bootstrap resamples of fruit. 329 fruit, 80/20 split with 5-fold cross-validation (kfold_329.json). Test: 66 fruit never used for training, model selection or hyperparameter search, predicted by the mean of the 5 fold models. 5-fold CV: out-of-fold predictions for the 263 development fruit; each fold model chose its checkpoint on its own held-out fold, and folds 1–2 were also used for the hyperparameter search, so CV metrics are slightly optimistic. Missing n: weights of 18, 19 (test) and 28, 29 (development) masked as suspected transpositions; 257 side B, 293 and 294 height masked as implausible.

## Table 2. Small CNN vs baseline models (same folds and test set)

| Set       | Model                      |   SSC R² |   SSC MAE |   SSC RMSE | Fresh weight R²   |   Fresh weight MAE |   Fresh weight RMSE | Height R²   |   Height MAE |   Height RMSE | Width R²   |   Width MAE |   Width RMSE |
|:----------|:---------------------------|---------:|----------:|-----------:|:------------------|-------------------:|--------------------:|:------------|-------------:|--------------:|:-----------|------------:|-------------:|
| Test      | Small CNN (scratch, tuned) |     0.4  |      0.84 |       1.14 | 0.97              |               0.08 |                0.13 | 0.80        |         0.36 |          0.45 | 0.95       |        0.35 |         0.45 |
| Test      | VGG16-BN (fine-tuned)      |     0.47 |      0.83 |       1.07 | 0.97              |               0.11 |                0.14 | 0.81        |         0.37 |          0.44 | 0.95       |        0.38 |         0.46 |
| Test      | Frozen VGG16-BN + ridge    |     0.38 |      0.89 |       1.16 | 0.96              |               0.12 |                0.16 | 0.77        |         0.39 |          0.48 | 0.95       |        0.36 |         0.45 |
| Test      | Features + ridge           |     0.24 |      1    |       1.28 | 0.98              |               0.07 |                0.1  | 0.80        |         0.36 |          0.45 | 0.98       |        0.25 |         0.31 |
| Test      | Features + random forest   |     0.34 |      0.89 |       1.19 | 0.98              |               0.09 |                0.12 | 0.80        |         0.36 |          0.45 | 0.97       |        0.28 |         0.35 |
| Test      | Training mean              |     0    |      1.17 |       1.48 | 0.00              |               0.63 |                0.78 | −0.01       |         0.83 |          1.01 | −0.01      |        1.66 |         2.02 |
| 5-fold CV | Small CNN (scratch, tuned) |     0.46 |      0.88 |       1.16 | 0.96              |               0.09 |                0.15 | 0.79        |         0.38 |          0.47 | 0.93       |        0.37 |         0.47 |
| 5-fold CV | VGG16-BN (fine-tuned)      |     0.5  |      0.85 |       1.11 | 0.91              |               0.16 |                0.21 | 0.79        |         0.38 |          0.47 | 0.89       |        0.49 |         0.62 |
| 5-fold CV | Frozen VGG16-BN + ridge    |     0.47 |      0.87 |       1.15 | 0.92              |               0.14 |                0.21 | 0.79        |         0.36 |          0.47 | 0.91       |        0.43 |         0.56 |
| 5-fold CV | Features + ridge           |     0.38 |      0.97 |       1.24 | 0.95              |               0.09 |                0.15 | 0.80        |         0.36 |          0.46 | 0.95       |        0.3  |         0.41 |
| 5-fold CV | Features + random forest   |     0.37 |      0.98 |       1.25 | 0.93              |               0.11 |                0.19 | 0.77        |         0.39 |          0.49 | 0.93       |        0.34 |         0.49 |
| 5-fold CV | Training mean              |     0    |      1.22 |       1.58 | −0.01             |               0.55 |                0.72 | −0.01       |         0.82 |          1.03 | −0.01      |        1.45 |         1.84 |

Units: SSC °Brix, weight g, height and width mm. Full table with CIs for all six traits: tableS1_all_models_all_traits_with_CI.csv.

## Table 3. Paired bootstrap: MAE difference (baseline − small CNN)

| Set       | Trait        | Baseline                 | ΔMAE baseline − small CNN (95% CI)   |   P(small CNN lower MAE) |
|:----------|:-------------|:-------------------------|:-------------------------------------|-------------------------:|
| 5-fold CV | SSC          | VGG16-BN (fine-tuned)    | −0.03 (−0.08 to 0.02)                |                    0.141 |
| 5-fold CV | SSC          | Frozen VGG16-BN + ridge  | −0.01 (−0.07 to 0.05)                |                    0.385 |
| 5-fold CV | SSC          | Features + ridge         | 0.09 (0.05 to 0.14)                  |                    1     |
| 5-fold CV | SSC          | Features + random forest | 0.10 (0.06 to 0.15)                  |                    1     |
| 5-fold CV | SSC          | Training mean            | 0.34 (0.25 to 0.44)                  |                    1     |
| 5-fold CV | Fresh weight | VGG16-BN (fine-tuned)    | 0.07 (0.06 to 0.08)                  |                    1     |
| 5-fold CV | Fresh weight | Frozen VGG16-BN + ridge  | 0.05 (0.03 to 0.06)                  |                    1     |
| 5-fold CV | Fresh weight | Features + ridge         | 0.00 (−0.01 to 0.01)                 |                    0.66  |
| 5-fold CV | Fresh weight | Features + random forest | 0.02 (0.01 to 0.03)                  |                    0.998 |
| 5-fold CV | Fresh weight | Training mean            | 0.46 (0.41 to 0.52)                  |                    1     |
| 5-fold CV | Height       | VGG16-BN (fine-tuned)    | 0.00 (−0.03 to 0.03)                 |                    0.519 |
| 5-fold CV | Height       | Frozen VGG16-BN + ridge  | −0.02 (−0.05 to 0.02)                |                    0.18  |
| 5-fold CV | Height       | Features + ridge         | −0.01 (−0.04 to 0.01)                |                    0.146 |
| 5-fold CV | Height       | Features + random forest | 0.01 (−0.01 to 0.04)                 |                    0.878 |
| 5-fold CV | Height       | Training mean            | 0.44 (0.36 to 0.52)                  |                    1     |
| 5-fold CV | Width        | VGG16-BN (fine-tuned)    | 0.13 (0.09 to 0.16)                  |                    1     |
| 5-fold CV | Width        | Frozen VGG16-BN + ridge  | 0.06 (0.02 to 0.10)                  |                    0.999 |
| 5-fold CV | Width        | Features + ridge         | −0.07 (−0.10 to −0.04)               |                    0     |
| 5-fold CV | Width        | Features + random forest | −0.03 (−0.06 to 0.01)                |                    0.051 |
| 5-fold CV | Width        | Training mean            | 1.08 (0.95 to 1.22)                  |                    1     |
| Test      | SSC          | VGG16-BN (fine-tuned)    | −0.01 (−0.08 to 0.06)                |                    0.37  |
| Test      | SSC          | Frozen VGG16-BN + ridge  | 0.05 (−0.06 to 0.16)                 |                    0.846 |
| Test      | SSC          | Features + ridge         | 0.16 (0.05 to 0.26)                  |                    0.998 |
| Test      | SSC          | Features + random forest | 0.05 (−0.05 to 0.15)                 |                    0.852 |
| Test      | SSC          | Training mean            | 0.33 (0.13 to 0.52)                  |                    1     |
| Test      | Fresh weight | VGG16-BN (fine-tuned)    | 0.03 (0.02 to 0.05)                  |                    1     |
| Test      | Fresh weight | Frozen VGG16-BN + ridge  | 0.05 (0.03 to 0.07)                  |                    1     |
| Test      | Fresh weight | Features + ridge         | 0.00 (−0.03 to 0.02)                 |                    0.449 |
| Test      | Fresh weight | Features + random forest | 0.01 (−0.01 to 0.04)                 |                    0.877 |
| Test      | Fresh weight | Training mean            | 0.55 (0.46 to 0.65)                  |                    1     |
| Test      | Height       | VGG16-BN (fine-tuned)    | 0.01 (−0.03 to 0.05)                 |                    0.668 |
| Test      | Height       | Frozen VGG16-BN + ridge  | 0.03 (−0.04 to 0.10)                 |                    0.788 |
| Test      | Height       | Features + ridge         | 0.00 (−0.06 to 0.05)                 |                    0.531 |
| Test      | Height       | Features + random forest | 0.00 (−0.04 to 0.03)                 |                    0.475 |
| Test      | Height       | Training mean            | 0.46 (0.32 to 0.62)                  |                    1     |
| Test      | Width        | VGG16-BN (fine-tuned)    | 0.03 (−0.03 to 0.09)                 |                    0.838 |
| Test      | Width        | Frozen VGG16-BN + ridge  | 0.01 (−0.06 to 0.08)                 |                    0.579 |
| Test      | Width        | Features + ridge         | −0.10 (−0.17 to −0.03)               |                    0.001 |
| Test      | Width        | Features + random forest | −0.07 (−0.13 to −0.01)               |                    0.009 |
| Test      | Width        | Training mean            | 1.31 (1.06 to 1.59)                  |                    1     |

Positive ΔMAE = small CNN more accurate. A CI excluding 0 indicates a clear difference.
