# Results tables

Experiments still ongoing

## Table 1. Fine-tuned VGG16-BN, per-fruit performance

| Set        | Trait                |   n | R² (95% CI)         | MAE (95% CI)        | RMSE (95% CI)       |
|:-----------|:---------------------|----:|:--------------------|:--------------------|:--------------------|
| Test       | SSC (°Brix)          |  56 | 0.46 (0.18 to 0.65) | 0.81 (0.64 to 0.99) | 1.06 (0.81 to 1.31) |
| Test       | Fresh weight (g)     |  54 | 0.95 (0.92 to 0.97) | 0.15 (0.13 to 0.18) | 0.18 (0.15 to 0.20) |
| Test       | Height (mm)          |  56 | 0.72 (0.54 to 0.83) | 0.46 (0.38 to 0.54) | 0.55 (0.46 to 0.63) |
| Test       | Side A diameter (mm) |  56 | 0.91 (0.84 to 0.95) | 0.50 (0.41 to 0.60) | 0.63 (0.52 to 0.73) |
| Test       | Side B diameter (mm) |  56 | 0.90 (0.83 to 0.93) | 0.56 (0.46 to 0.66) | 0.68 (0.57 to 0.78) |
| Test       | Width (mm)           |  56 | 0.92 (0.87 to 0.95) | 0.49 (0.42 to 0.57) | 0.58 (0.50 to 0.67) |
| Validation | SSC (°Brix)          |  28 | 0.61 (0.25 to 0.79) | 0.70 (0.52 to 0.88) | 0.85 (0.66 to 1.03) |
| Validation | Fresh weight (g)     |  28 | 0.96 (0.91 to 0.98) | 0.14 (0.11 to 0.16) | 0.15 (0.12 to 0.19) |
| Validation | Height (mm)          |  28 | 0.66 (0.29 to 0.83) | 0.45 (0.34 to 0.58) | 0.56 (0.42 to 0.70) |
| Validation | Side A diameter (mm) |  28 | 0.88 (0.75 to 0.95) | 0.49 (0.36 to 0.62) | 0.60 (0.45 to 0.75) |
| Validation | Side B diameter (mm) |  28 | 0.92 (0.82 to 0.96) | 0.43 (0.32 to 0.56) | 0.53 (0.38 to 0.69) |
| Validation | Width (mm)           |  28 | 0.92 (0.83 to 0.96) | 0.40 (0.29 to 0.51) | 0.50 (0.37 to 0.64) |

95% CIs from 2,000 bootstrap resamples of fruit. Test set: 56 fruit never used for training or model selection; validation set: 28 fruit used only to choose the training epoch. Weight n is 54/28 because two test fruit with suspected transposed weights were excluded.

## Table 2. VGG16-BN vs baseline models (same split)

| Set        | Model                                | SSC R²   |   SSC MAE |   SSC RMSE | Fresh weight R²   |   Fresh weight MAE |   Fresh weight RMSE | Height R²   |   Height MAE |   Height RMSE | Width R²   |   Width MAE |   Width RMSE |
|:-----------|:-------------------------------------|:---------|----------:|-----------:|:------------------|-------------------:|--------------------:|:------------|-------------:|--------------:|:-----------|------------:|-------------:|
| Test       | VGG16-BN (fine-tuned)                | 0.46     |      0.81 |       1.06 | 0.95              |               0.15 |                0.18 | 0.72        |         0.46 |          0.55 | 0.92       |        0.49 |         0.58 |
| Test       | Small CNN (from scratch)             | 0.42     |      0.82 |       1.1  | 0.98              |               0.06 |                0.11 | 0.81        |         0.36 |          0.45 | 0.95       |        0.36 |         0.46 |
| Test       | Frozen VGG16-BN features + ridge     | 0.42     |      0.86 |       1.09 | 0.96              |               0.13 |                0.16 | 0.77        |         0.4  |          0.49 | 0.94       |        0.39 |         0.49 |
| Test       | Colour/size features + random forest | 0.38     |      0.88 |       1.13 | 0.97              |               0.1  |                0.13 | 0.81        |         0.36 |          0.45 | 0.96       |        0.32 |         0.4  |
| Test       | Colour/size features + ridge         | 0.27     |      0.94 |       1.23 | 0.99              |               0.07 |                0.1  | 0.82        |         0.34 |          0.44 | 0.98       |        0.25 |         0.3  |
| Test       | Training mean                        | −0.01    |      1.14 |       1.45 | 0.00              |               0.65 |                0.81 | 0.00        |         0.84 |          1.04 | −0.01      |        1.71 |         2.1  |
| Validation | VGG16-BN (fine-tuned)                | 0.61     |      0.7  |       0.85 | 0.96              |               0.14 |                0.15 | 0.66        |         0.45 |          0.56 | 0.92       |        0.4  |         0.5  |
| Validation | Small CNN (from scratch)             | 0.60     |      0.74 |       0.86 | 0.99              |               0.07 |                0.09 | 0.75        |         0.37 |          0.48 | 0.96       |        0.31 |         0.37 |
| Validation | Frozen VGG16-BN features + ridge     | 0.58     |      0.76 |       0.88 | 0.96              |               0.13 |                0.16 | 0.67        |         0.44 |          0.55 | 0.94       |        0.36 |         0.45 |
| Validation | Colour/size features + random forest | 0.53     |      0.81 |       0.93 | 0.96              |               0.11 |                0.15 | 0.69        |         0.43 |          0.54 | 0.94       |        0.36 |         0.43 |
| Validation | Colour/size features + ridge         | 0.44     |      0.9  |       1.02 | 0.98              |               0.09 |                0.11 | 0.71        |         0.42 |          0.53 | 0.96       |        0.3  |         0.37 |
| Validation | Training mean                        | −0.01    |      1.1  |       1.37 | −0.01             |               0.6  |                0.77 | −0.01       |         0.78 |          0.97 | −0.01      |        1.45 |         1.8  |

Units: SSC °Brix, weight g, height and width mm. Full table with CIs for all six traits: tableS1_all_models_all_traits_with_CI.csv.

## Table 3. Paired bootstrap: MAE difference (baseline − VGG16-BN)

| Set        | Trait        | Baseline                             | ΔMAE baseline − VGG (95% CI)   |   P(VGG lower MAE) |
|:-----------|:-------------|:-------------------------------------|:-------------------------------|-------------------:|
| Validation | SSC          | Small CNN (from scratch)             | 0.04 (−0.08 to 0.17)           |              0.729 |
| Validation | SSC          | Frozen VGG16-BN features + ridge     | 0.06 (−0.10 to 0.23)           |              0.804 |
| Validation | SSC          | Colour/size features + random forest | 0.11 (−0.03 to 0.25)           |              0.933 |
| Validation | SSC          | Colour/size features + ridge         | 0.20 (0.04 to 0.36)            |              0.995 |
| Validation | SSC          | Training mean                        | 0.40 (0.06 to 0.74)            |              0.992 |
| Validation | Fresh weight | Small CNN (from scratch)             | −0.07 (−0.10 to −0.04)         |              0     |
| Validation | Fresh weight | Frozen VGG16-BN features + ridge     | −0.01 (−0.05 to 0.04)          |              0.396 |
| Validation | Fresh weight | Colour/size features + random forest | −0.03 (−0.07 to 0.02)          |              0.136 |
| Validation | Fresh weight | Colour/size features + ridge         | −0.04 (−0.08 to −0.01)         |              0.009 |
| Validation | Fresh weight | Training mean                        | 0.47 (0.29 to 0.64)            |              1     |
| Validation | Height       | Small CNN (from scratch)             | −0.09 (−0.17 to −0.01)         |              0.014 |
| Validation | Height       | Frozen VGG16-BN features + ridge     | −0.01 (−0.15 to 0.14)          |              0.43  |
| Validation | Height       | Colour/size features + random forest | −0.02 (−0.10 to 0.07)          |              0.3   |
| Validation | Height       | Colour/size features + ridge         | −0.03 (−0.12 to 0.06)          |              0.251 |
| Validation | Height       | Training mean                        | 0.33 (0.08 to 0.58)            |              0.996 |
| Validation | Width        | Small CNN (from scratch)             | −0.09 (−0.19 to 0.01)          |              0.044 |
| Validation | Width        | Frozen VGG16-BN features + ridge     | −0.03 (−0.16 to 0.11)          |              0.325 |
| Validation | Width        | Colour/size features + random forest | −0.04 (−0.17 to 0.09)          |              0.272 |
| Validation | Width        | Colour/size features + ridge         | −0.10 (−0.21 to 0.02)          |              0.048 |
| Validation | Width        | Training mean                        | 1.06 (0.67 to 1.49)            |              1     |
| Test       | SSC          | Small CNN (from scratch)             | 0.01 (−0.10 to 0.13)           |              0.555 |
| Test       | SSC          | Frozen VGG16-BN features + ridge     | 0.05 (−0.08 to 0.18)           |              0.764 |
| Test       | SSC          | Colour/size features + random forest | 0.07 (−0.06 to 0.20)           |              0.846 |
| Test       | SSC          | Colour/size features + ridge         | 0.14 (0.00 to 0.27)            |              0.975 |
| Test       | SSC          | Training mean                        | 0.33 (0.11 to 0.55)            |              0.999 |
| Test       | Fresh weight | Small CNN (from scratch)             | −0.09 (−0.11 to −0.06)         |              0     |
| Test       | Fresh weight | Frozen VGG16-BN features + ridge     | −0.02 (−0.06 to 0.01)          |              0.108 |
| Test       | Fresh weight | Colour/size features + random forest | −0.05 (−0.08 to −0.03)         |              0     |
| Test       | Fresh weight | Colour/size features + ridge         | −0.08 (−0.10 to −0.05)         |              0     |
| Test       | Fresh weight | Training mean                        | 0.49 (0.36 to 0.62)            |              1     |
| Test       | Height       | Small CNN (from scratch)             | −0.10 (−0.16 to −0.03)         |              0.002 |
| Test       | Height       | Frozen VGG16-BN features + ridge     | −0.06 (−0.16 to 0.05)          |              0.132 |
| Test       | Height       | Colour/size features + random forest | −0.10 (−0.17 to −0.02)         |              0.005 |
| Test       | Height       | Colour/size features + ridge         | −0.11 (−0.20 to −0.02)         |              0.007 |
| Test       | Height       | Training mean                        | 0.38 (0.20 to 0.58)            |              1     |
| Test       | Width        | Small CNN (from scratch)             | −0.13 (−0.22 to −0.04)         |              0.003 |
| Test       | Width        | Frozen VGG16-BN features + ridge     | −0.10 (−0.20 to 0.00)          |              0.026 |
| Test       | Width        | Colour/size features + random forest | −0.18 (−0.28 to −0.08)         |              0.001 |
| Test       | Width        | Colour/size features + ridge         | −0.25 (−0.33 to −0.17)         |              0     |
| Test       | Width        | Training mean                        | 1.21 (0.90 to 1.56)            |              1     |

Positive ΔMAE = VGG16-BN more accurate. A CI excluding 0 indicates a clear difference.
