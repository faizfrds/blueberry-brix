# Results tables

## Table 1. Fine-tuned VGG16-BN, per-fruit performance

| Set        | Trait                |   n | R² (95% CI)         | MAE (95% CI)        | RMSE (95% CI)       |
|:-----------|:---------------------|----:|:--------------------|:--------------------|:--------------------|
| Test       | SSC (°Brix)          |  14 | 0.67 (0.31 to 0.79) | 0.79 (0.51 to 1.10) | 0.96 (0.66 to 1.23) |
| Test       | Fresh weight (g)     |  13 | 0.99 (0.96 to 0.99) | 0.07 (0.04 to 0.10) | 0.08 (0.05 to 0.11) |
| Test       | Height (mm)          |  14 | 0.91 (0.77 to 0.95) | 0.31 (0.19 to 0.45) | 0.40 (0.27 to 0.51) |
| Test       | Side A diameter (mm) |  14 | 0.93 (0.82 to 0.97) | 0.37 (0.23 to 0.52) | 0.46 (0.29 to 0.60) |
| Test       | Side B diameter (mm) |  14 | 0.93 (0.80 to 0.95) | 0.51 (0.36 to 0.67) | 0.59 (0.43 to 0.75) |
| Test       | Width (mm)           |  14 | 0.97 (0.90 to 0.98) | 0.32 (0.23 to 0.41) | 0.36 (0.27 to 0.44) |
| Validation | SSC (°Brix)          |  56 | 0.45 (0.22 to 0.60) | 0.89 (0.71 to 1.09) | 1.14 (0.92 to 1.35) |
| Validation | Fresh weight (g)     |  56 | 0.97 (0.96 to 0.98) | 0.08 (0.06 to 0.10) | 0.10 (0.08 to 0.12) |
| Validation | Height (mm)          |  56 | 0.83 (0.69 to 0.90) | 0.28 (0.22 to 0.35) | 0.37 (0.29 to 0.47) |
| Validation | Side A diameter (mm) |  56 | 0.84 (0.68 to 0.93) | 0.51 (0.40 to 0.65) | 0.70 (0.48 to 0.96) |
| Validation | Side B diameter (mm) |  56 | 0.93 (0.90 to 0.95) | 0.39 (0.32 to 0.46) | 0.47 (0.40 to 0.54) |
| Validation | Width (mm)           |  56 | 0.93 (0.86 to 0.96) | 0.37 (0.29 to 0.45) | 0.48 (0.36 to 0.61) |

95% CIs from 2,000 bootstrap resamples of fruit. 75/20/5 split (split_75_20_5.json). Test set: 14 fruit never used for training or model selection; validation set: 56 fruit used only to choose the training epoch. Weight n is 13/56 because one test fruit (19) with a suspected transposed weight was excluded (18, 28 and 29 are in training). With only 14 test fruit the test CIs are very wide.

## Table 2. VGG16-BN vs baseline models (same split)

| Set        | Model                    | SSC R²   |   SSC MAE |   SSC RMSE | Fresh weight R²   |   Fresh weight MAE |   Fresh weight RMSE | Height R²   |   Height MAE |   Height RMSE | Width R²   |   Width MAE |   Width RMSE |
|:-----------|:-------------------------|:---------|----------:|-----------:|:------------------|-------------------:|--------------------:|:------------|-------------:|--------------:|:-----------|------------:|-------------:|
| Test       | VGG16-BN (fine-tuned)    | 0.67     |      0.79 |       0.96 | 0.99              |               0.07 |                0.08 | 0.91        |         0.31 |          0.4  | 0.97       |        0.32 |         0.36 |
| Test       | Small CNN (scratch)      | 0.67     |      0.74 |       0.97 | 0.98              |               0.07 |                0.09 | 0.87        |         0.42 |          0.48 | 0.95       |        0.38 |         0.44 |
| Test       | Frozen VGG16-BN + ridge  | 0.54     |      0.87 |       1.13 | 0.97              |               0.1  |                0.13 | 0.87        |         0.38 |          0.48 | 0.96       |        0.35 |         0.4  |
| Test       | Features + random forest | 0.49     |      0.92 |       1.2  | 0.96              |               0.11 |                0.14 | 0.81        |         0.48 |          0.59 | 0.97       |        0.31 |         0.35 |
| Test       | Features + ridge         | 0.44     |      0.95 |       1.25 | 0.99              |               0.06 |                0.08 | 0.89        |         0.31 |          0.45 | 0.98       |        0.25 |         0.31 |
| Test       | Training mean            | 0.00     |      1.35 |       1.68 | −0.06             |               0.59 |                0.73 | −0.10       |         1.1  |          1.4  | −0.13      |        1.64 |         2.09 |
| Validation | VGG16-BN (fine-tuned)    | 0.45     |      0.89 |       1.14 | 0.97              |               0.08 |                0.1  | 0.83        |         0.28 |          0.37 | 0.93       |        0.37 |         0.48 |
| Validation | Small CNN (scratch)      | 0.38     |      0.95 |       1.22 | 0.99              |               0.05 |                0.07 | 0.83        |         0.28 |          0.37 | 0.94       |        0.29 |         0.42 |
| Validation | Frozen VGG16-BN + ridge  | 0.41     |      0.93 |       1.19 | 0.92              |               0.14 |                0.18 | 0.78        |         0.32 |          0.42 | 0.89       |        0.48 |         0.6  |
| Validation | Features + random forest | 0.32     |      0.99 |       1.27 | 0.96              |               0.09 |                0.12 | 0.83        |         0.29 |          0.38 | 0.94       |        0.32 |         0.44 |
| Validation | Features + ridge         | 0.22     |      1.09 |       1.37 | 0.97              |               0.08 |                0.1  | 0.81        |         0.3  |          0.39 | 0.95       |        0.26 |         0.39 |
| Validation | Training mean            | −0.01    |      1.23 |       1.55 | −0.07             |               0.54 |                0.65 | −0.07       |         0.76 |          0.93 | −0.04      |        1.5  |         1.81 |

Units: SSC °Brix, weight g, height and width mm. Full table with CIs for all six traits: tableS1_all_models_all_traits_with_CI.csv.

## Table 3. Paired bootstrap: MAE difference (baseline − VGG16-BN)

| Set        | Trait        | Baseline                 | ΔMAE baseline − VGG (95% CI)   |   P(VGG lower MAE) |
|:-----------|:-------------|:-------------------------|:-------------------------------|-------------------:|
| Validation | SSC          | Small CNN (scratch)      | 0.05 (−0.02 to 0.12)           |              0.934 |
| Validation | SSC          | Frozen VGG16-BN + ridge  | 0.03 (−0.07 to 0.14)           |              0.726 |
| Validation | SSC          | Features + random forest | 0.10 (0.00 to 0.20)            |              0.975 |
| Validation | SSC          | Features + ridge         | 0.19 (0.08 to 0.31)            |              1     |
| Validation | SSC          | Training mean            | 0.33 (0.13 to 0.53)            |              1     |
| Validation | Fresh weight | Small CNN (scratch)      | −0.03 (−0.04 to −0.01)         |              0.002 |
| Validation | Fresh weight | Frozen VGG16-BN + ridge  | 0.06 (0.03 to 0.09)            |              1     |
| Validation | Fresh weight | Features + random forest | 0.01 (−0.01 to 0.04)           |              0.857 |
| Validation | Fresh weight | Features + ridge         | 0.00 (−0.02 to 0.02)           |              0.623 |
| Validation | Fresh weight | Training mean            | 0.46 (0.36 to 0.56)            |              1     |
| Validation | Height       | Small CNN (scratch)      | 0.00 (−0.04 to 0.04)           |              0.505 |
| Validation | Height       | Frozen VGG16-BN + ridge  | 0.04 (−0.03 to 0.11)           |              0.879 |
| Validation | Height       | Features + random forest | 0.01 (−0.04 to 0.06)           |              0.659 |
| Validation | Height       | Features + ridge         | 0.02 (−0.03 to 0.07)           |              0.777 |
| Validation | Height       | Training mean            | 0.48 (0.34 to 0.62)            |              1     |
| Validation | Width        | Small CNN (scratch)      | −0.07 (−0.12 to −0.02)         |              0.006 |
| Validation | Width        | Frozen VGG16-BN + ridge  | 0.11 (0.03 to 0.19)            |              0.996 |
| Validation | Width        | Features + random forest | −0.05 (−0.12 to 0.03)          |              0.108 |
| Validation | Width        | Features + ridge         | −0.11 (−0.16 to −0.04)         |              0.001 |
| Validation | Width        | Training mean            | 1.14 (0.88 to 1.42)            |              1     |
| Test       | SSC          | Small CNN (scratch)      | −0.05 (−0.18 to 0.07)          |              0.238 |
| Test       | SSC          | Frozen VGG16-BN + ridge  | 0.08 (−0.07 to 0.24)           |              0.851 |
| Test       | SSC          | Features + random forest | 0.13 (−0.08 to 0.36)           |              0.879 |
| Test       | SSC          | Features + ridge         | 0.16 (−0.07 to 0.40)           |              0.917 |
| Test       | SSC          | Training mean            | 0.56 (0.21 to 0.94)            |              0.999 |
| Test       | Fresh weight | Small CNN (scratch)      | 0.01 (−0.03 to 0.04)           |              0.627 |
| Test       | Fresh weight | Frozen VGG16-BN + ridge  | 0.03 (−0.01 to 0.08)           |              0.943 |
| Test       | Fresh weight | Features + random forest | 0.04 (0.00 to 0.09)            |              0.971 |
| Test       | Fresh weight | Features + ridge         | −0.01 (−0.06 to 0.03)          |              0.298 |
| Test       | Fresh weight | Training mean            | 0.52 (0.30 to 0.78)            |              1     |
| Test       | Height       | Small CNN (scratch)      | 0.10 (−0.02 to 0.23)           |              0.954 |
| Test       | Height       | Frozen VGG16-BN + ridge  | 0.06 (−0.10 to 0.25)           |              0.752 |
| Test       | Height       | Features + random forest | 0.17 (−0.04 to 0.40)           |              0.945 |
| Test       | Height       | Features + ridge         | 0.00 (−0.16 to 0.16)           |              0.49  |
| Test       | Height       | Training mean            | 0.78 (0.37 to 1.23)            |              1     |
| Test       | Width        | Small CNN (scratch)      | 0.07 (−0.03 to 0.17)           |              0.921 |
| Test       | Width        | Frozen VGG16-BN + ridge  | 0.03 (−0.11 to 0.17)           |              0.664 |
| Test       | Width        | Features + random forest | −0.01 (−0.16 to 0.13)          |              0.438 |
| Test       | Width        | Features + ridge         | −0.07 (−0.19 to 0.06)          |              0.154 |
| Test       | Width        | Training mean            | 1.32 (0.66 to 2.03)            |              1     |

Positive ΔMAE = VGG16-BN more accurate. A CI excluding 0 indicates a clear difference.
