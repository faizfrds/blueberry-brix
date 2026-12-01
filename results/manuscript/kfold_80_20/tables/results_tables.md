# Results tables

## Table 1. Fine-tuned VGG16-BN, per-fruit performance

| Set       | Trait                |   n | R² (95% CI)         | MAE (95% CI)        | RMSE (95% CI)       |
|:----------|:---------------------|----:|:--------------------|:--------------------|:--------------------|
| Test      | SSC (°Brix)          |  56 | 0.50 (0.28 to 0.65) | 0.78 (0.61 to 0.95) | 1.02 (0.80 to 1.23) |
| Test      | Fresh weight (g)     |  54 | 0.98 (0.97 to 0.99) | 0.08 (0.06 to 0.10) | 0.11 (0.08 to 0.15) |
| Test      | Height (mm)          |  56 | 0.81 (0.67 to 0.88) | 0.38 (0.33 to 0.45) | 0.46 (0.38 to 0.53) |
| Test      | Side A diameter (mm) |  56 | 0.94 (0.91 to 0.96) | 0.42 (0.36 to 0.49) | 0.50 (0.43 to 0.56) |
| Test      | Side B diameter (mm) |  56 | 0.94 (0.91 to 0.96) | 0.41 (0.34 to 0.50) | 0.51 (0.42 to 0.60) |
| Test      | Width (mm)           |  56 | 0.96 (0.94 to 0.97) | 0.33 (0.27 to 0.39) | 0.41 (0.34 to 0.47) |
| 5-fold CV | SSC (°Brix)          | 224 | 0.52 (0.43 to 0.59) | 0.83 (0.74 to 0.91) | 1.06 (0.95 to 1.18) |
| 5-fold CV | Fresh weight (g)     | 222 | 0.95 (0.92 to 0.97) | 0.11 (0.10 to 0.13) | 0.16 (0.12 to 0.20) |
| 5-fold CV | Height (mm)          | 224 | 0.78 (0.72 to 0.83) | 0.38 (0.34 to 0.41) | 0.47 (0.43 to 0.51) |
| 5-fold CV | Side A diameter (mm) | 224 | 0.88 (0.84 to 0.91) | 0.46 (0.41 to 0.52) | 0.62 (0.54 to 0.70) |
| 5-fold CV | Side B diameter (mm) | 224 | 0.91 (0.88 to 0.93) | 0.45 (0.40 to 0.49) | 0.57 (0.51 to 0.62) |
| 5-fold CV | Width (mm)           | 224 | 0.92 (0.90 to 0.94) | 0.38 (0.34 to 0.42) | 0.49 (0.44 to 0.54) |

95% CIs from 2,000 bootstrap resamples of fruit. 80/20 split with 5-fold cross-validation (kfold_80_20.json). Test: 56 fruit never used for training or model selection, predicted by the mean of the 5 fold models. 5-fold CV: out-of-fold predictions for the 224 development fruit; each fold model chose its checkpoint on its own held-out fold, so CV metrics are slightly optimistic. Weight n is 54/222 because of the four suspected transposed weights (18, 19 in test; 28, 29 in development).

## Table 2. VGG16-BN vs baseline models (same split)

| Set       | Model                    | SSC R²   |   SSC MAE |   SSC RMSE |   Fresh weight R² |   Fresh weight MAE |   Fresh weight RMSE | Height R²   |   Height MAE |   Height RMSE | Width R²   |   Width MAE |   Width RMSE |
|:----------|:-------------------------|:---------|----------:|-----------:|------------------:|-------------------:|--------------------:|:------------|-------------:|--------------:|:-----------|------------:|-------------:|
| Test      | VGG16-BN (fine-tuned)    | 0.50     |      0.78 |       1.02 |              0.98 |               0.08 |                0.11 | 0.81        |         0.38 |          0.46 | 0.96       |        0.33 |         0.41 |
| Test      | Small CNN (scratch)      | 0.45     |      0.78 |       1.07 |              0.98 |               0.07 |                0.11 | 0.82        |         0.35 |          0.44 | 0.95       |        0.36 |         0.46 |
| Test      | Frozen VGG16-BN + ridge  | 0.46     |      0.83 |       1.06 |              0.96 |               0.13 |                0.16 | 0.81        |         0.36 |          0.46 | 0.94       |        0.4  |         0.49 |
| Test      | Features + random forest | 0.42     |      0.84 |       1.09 |              0.98 |               0.09 |                0.12 | 0.83        |         0.35 |          0.43 | 0.97       |        0.3  |         0.38 |
| Test      | Features + ridge         | 0.30     |      0.92 |       1.21 |              0.99 |               0.07 |                0.1  | 0.82        |         0.34 |          0.44 | 0.98       |        0.24 |         0.29 |
| Test      | Training mean            | −0.01    |      1.13 |       1.45 |              0    |               0.65 |                0.81 | −0.01       |         0.84 |          1.04 | −0.01      |        1.71 |         2.1  |
| 5-fold CV | VGG16-BN (fine-tuned)    | 0.52     |      0.83 |       1.06 |              0.95 |               0.11 |                0.16 | 0.78        |         0.38 |          0.47 | 0.92       |        0.38 |         0.49 |
| 5-fold CV | Small CNN (scratch)      | 0.48     |      0.85 |       1.11 |              0.97 |               0.07 |                0.13 | 0.82        |         0.34 |          0.43 | 0.95       |        0.33 |         0.41 |
| 5-fold CV | Frozen VGG16-BN + ridge  | 0.43     |      0.88 |       1.16 |              0.93 |               0.14 |                0.2  | 0.80        |         0.35 |          0.45 | 0.91       |        0.42 |         0.54 |
| 5-fold CV | Features + random forest | 0.36     |      0.97 |       1.23 |              0.94 |               0.1  |                0.17 | 0.76        |         0.39 |          0.5  | 0.93       |        0.34 |         0.48 |
| 5-fold CV | Features + ridge         | 0.36     |      0.95 |       1.23 |              0.97 |               0.08 |                0.13 | 0.81        |         0.35 |          0.44 | 0.96       |        0.27 |         0.36 |
| 5-fold CV | Training mean            | 0.00     |      1.17 |       1.54 |              0    |               0.56 |                0.73 | −0.01       |         0.8  |          1.02 | 0.00       |        1.42 |         1.81 |

Units: SSC °Brix, weight g, height and width mm. Full table with CIs for all six traits: tableS1_all_models_all_traits_with_CI.csv.

## Table 3. Paired bootstrap: MAE difference (baseline − VGG16-BN)

| Set       | Trait        | Baseline                 | ΔMAE baseline − VGG (95% CI)   |   P(VGG lower MAE) |
|:----------|:-------------|:-------------------------|:-------------------------------|-------------------:|
| 5-fold CV | SSC          | Small CNN (scratch)      | 0.03 (−0.01 to 0.07)           |              0.91  |
| 5-fold CV | SSC          | Frozen VGG16-BN + ridge  | 0.05 (−0.01 to 0.11)           |              0.955 |
| 5-fold CV | SSC          | Features + random forest | 0.14 (0.08 to 0.20)            |              1     |
| 5-fold CV | SSC          | Features + ridge         | 0.12 (0.06 to 0.18)            |              1     |
| 5-fold CV | SSC          | Training mean            | 0.35 (0.24 to 0.46)            |              1     |
| 5-fold CV | Fresh weight | Small CNN (scratch)      | −0.04 (−0.05 to −0.03)         |              0     |
| 5-fold CV | Fresh weight | Frozen VGG16-BN + ridge  | 0.03 (0.01 to 0.04)            |              0.999 |
| 5-fold CV | Fresh weight | Features + random forest | −0.01 (−0.02 to 0.01)          |              0.227 |
| 5-fold CV | Fresh weight | Features + ridge         | −0.03 (−0.04 to −0.01)         |              0.001 |
| 5-fold CV | Fresh weight | Training mean            | 0.44 (0.39 to 0.51)            |              1     |
| 5-fold CV | Height       | Small CNN (scratch)      | −0.03 (−0.06 to −0.01)         |              0.004 |
| 5-fold CV | Height       | Frozen VGG16-BN + ridge  | −0.02 (−0.06 to 0.01)          |              0.111 |
| 5-fold CV | Height       | Features + random forest | 0.01 (−0.02 to 0.05)           |              0.761 |
| 5-fold CV | Height       | Features + ridge         | −0.03 (−0.06 to 0.01)          |              0.067 |
| 5-fold CV | Height       | Training mean            | 0.42 (0.35 to 0.51)            |              1     |
| 5-fold CV | Width        | Small CNN (scratch)      | −0.05 (−0.09 to −0.02)         |              0.001 |
| 5-fold CV | Width        | Frozen VGG16-BN + ridge  | 0.04 (−0.01 to 0.09)           |              0.955 |
| 5-fold CV | Width        | Features + random forest | −0.05 (−0.09 to 0.00)          |              0.03  |
| 5-fold CV | Width        | Features + ridge         | −0.11 (−0.15 to −0.07)         |              0     |
| 5-fold CV | Width        | Training mean            | 1.04 (0.90 to 1.19)            |              1     |
| Test      | SSC          | Small CNN (scratch)      | 0.01 (−0.07 to 0.09)           |              0.578 |
| Test      | SSC          | Frozen VGG16-BN + ridge  | 0.05 (−0.05 to 0.15)           |              0.853 |
| Test      | SSC          | Features + random forest | 0.06 (−0.04 to 0.17)           |              0.882 |
| Test      | SSC          | Features + ridge         | 0.14 (0.01 to 0.27)            |              0.984 |
| Test      | SSC          | Training mean            | 0.36 (0.15 to 0.56)            |              1     |
| Test      | Fresh weight | Small CNN (scratch)      | −0.01 (−0.03 to 0.00)          |              0.013 |
| Test      | Fresh weight | Frozen VGG16-BN + ridge  | 0.05 (0.02 to 0.07)            |              1     |
| Test      | Fresh weight | Features + random forest | 0.01 (−0.01 to 0.03)           |              0.853 |
| Test      | Fresh weight | Features + ridge         | −0.01 (−0.03 to 0.01)          |              0.296 |
| Test      | Fresh weight | Training mean            | 0.57 (0.45 to 0.69)            |              1     |
| Test      | Height       | Small CNN (scratch)      | −0.03 (−0.08 to 0.00)          |              0.042 |
| Test      | Height       | Frozen VGG16-BN + ridge  | −0.03 (−0.10 to 0.05)          |              0.233 |
| Test      | Height       | Features + random forest | −0.04 (−0.09 to 0.02)          |              0.087 |
| Test      | Height       | Features + ridge         | −0.04 (−0.11 to 0.03)          |              0.103 |
| Test      | Height       | Training mean            | 0.45 (0.28 to 0.63)            |              1     |
| Test      | Width        | Small CNN (scratch)      | 0.03 (−0.02 to 0.08)           |              0.875 |
| Test      | Width        | Frozen VGG16-BN + ridge  | 0.07 (−0.01 to 0.15)           |              0.95  |
| Test      | Width        | Features + random forest | −0.03 (−0.10 to 0.04)          |              0.207 |
| Test      | Width        | Features + ridge         | −0.09 (−0.15 to −0.02)         |              0.006 |
| Test      | Width        | Training mean            | 1.38 (1.07 to 1.70)            |              1     |

Positive ΔMAE = VGG16-BN more accurate. A CI excluding 0 indicates a clear difference.
