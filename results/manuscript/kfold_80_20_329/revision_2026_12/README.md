# Manuscript revision, December 2026: figures and methods

Figure files are in `../figures/revision_2026_12/` (PNG at 300 dpi or 600 dpi, plus PDF and SVG with editable text). Figure numbers follow the numbering in Fa's email of 2026-12-18 (Fig. 3 and the descriptive-statistics table were added by Fa).

| Manuscript | File | What changed |
|---|---|---|
| **Fig. 2** Model architectures | `fig_architecture_simple.*` | Redrawn and simplified (see below) |
| **Fig. 6** Small CNN prediction performance | `fig_pred_vs_measured_smallcnn.*` | Predicted vs measured, 2 × 2: (A) SSC, (B) fresh weight, (C) polar height, (D) equatorial width |
| **Fig. 7** Small CNN residual analysis | `fig_residuals_smallcnn.*` | Residuals vs measured, 2 × 2, same panel order |
| **Fig. 9** Accuracy vs computational cost | `fig_efficiency_ensemble.*` | New: (A) model size, (B) prediction time per fruit, both vs test SSC MAE, log x-axes |
| Fig. S# VGG16-BN prediction performance | `fig_pred_vs_measured_vgg16bn.*` | Moved to the supplement, split like Figs. 6 and 7 |
| Fig. S# VGG16-BN residual analysis | `fig_residuals_vgg16bn.*` | Moved to the supplement |
| Fig. S# Number of CV folds | `fig_k_sweep_brix_mae.*` (copied from `../k_sweep/`) | Moved to the supplement unchanged |
| Fig. S# Accuracy vs cost, single fold model | `fig_efficiency_single_model.*` | New, optional companion to Fig. 9 |
| Table S# Computational cost | `../model_cost/efficiency_summary.csv` | Every number behind Fig. 9 and Fig. S# |

Methods text: `methods_2_7_benchmarking.md` (new subsection) and `test_set_use_audit.md` (audit of test-set use, with replacement sentences for 2.4.3 and 2.5.6).

Scripts: `../code/plot_pred_resid_split.py` (Figs. 6, 7 and the VGG16-BN supplement figures), `../../code/plot_architecture_simple.py` (Fig. 2), `../model_cost/code/bench_ensemble.py` (timing) and `../model_cost/code/plot_efficiency.py` (Fig. 9).

## Figure 2: what was simplified

The old figure drew every layer of all six networks as 3-D slabs, plus the baselines, in eight panels. At journal width its text was 4–5 pt. The new figure is drawn at its printed size (180 mm), so every label is 7.5–10 pt.

- **Panel A** draws only the main model, the small CNN, as one pipeline: the input crop, five convolutional blocks (filters and feature-map size under each), then the shared head (global average pooling, dropout, linear layer) and the five outputs.
- **Panel B** replaces the five pretrained-network diagrams with a compact comparison: initialisation, a one-line description of the backbone, the number of features entering the head and the parameter count as a bar. These are standard published architectures, so the layer detail belongs in their original papers.
- **The baselines panel was dropped.** They are described in Section 2.6.4, and the figure is about the networks.

## Captions

**Figure 2.** Network architectures. (A) The small CNN trained from scratch and the regression head shared by all networks. Each block applies two 3 × 3 convolutions, each followed by batch normalisation and ReLU, then 2 × 2 max-pooling. The numbers below each block give the number of filters and the output feature-map size for a 160 × 160 px input. The head applies global average pooling (GAP), dropout (p = 0.3) and one linear layer with five outputs. Equatorial width is the mean of the two predicted equatorial diameters. (B) ImageNet-pretrained backbones evaluated in place of the small CNN. Each one's original classifier was replaced by the same head, and the whole network was fine-tuned. Parameter counts include the head.

**Figure 6.** Small CNN prediction performance: predicted versus measured values for (A) soluble solids content (SSC), (B) fresh weight, (C) polar height and (D) equatorial width. Circles are the 66 held-out test fruit, predicted by the mean of the five fold models. Squares are out-of-fold predictions for the 263 development fruit from 5-fold cross-validation (CV). The dashed line is the 1:1 line.

**Figure 7.** Small CNN residual analysis for (A) SSC, (B) fresh weight, (C) polar height and (D) equatorial width. Residual = predicted − measured. Same fruit and symbols as Fig. 6. The dashed line marks zero, the dotted lines are the 95% limits of agreement (bias ± 1.96 SD) and the solid line is the least-squares fit of residual on measured value. Bias, limits and slope are computed over test and CV fruit together.

**Figure 9.** Trade-off between predictive accuracy and computational cost. Test SSC MAE (n = 66) against (A) model size on disk and (B) CPU prediction time per fruit, both on logarithmic axes. Every point is the complete five-fold ensemble that produced the reported test predictions. Size is the sum of the five fold models' fp32 weight files. Time is the median wall-clock time to predict one fruit from its six 256 px crops, with four test-time views per photograph and all five fold models (Intel Xeon 2.1 GHz, 4 threads, no GPU). Section 2.7 gives the full protocol. The frozen VGG16-BN + ridge baseline shares one frozen backbone across its five fold ridge models. For the colour-feature baselines, time is dominated by feature extraction (~1 s per fruit). Training-mean baseline: test SSC MAE 1.17 °Brix (not shown).

**Figure S#** (optional) is the same as Fig. 9 for a single fold model. MAE is the mean over the five single fold models evaluated separately on the test set, and the error bars show ±1 SD across the five.

## Results worth knowing before writing the Results section

These come straight from `efficiency_summary.csv`. They are not interpretation for the paper, but they affect how Fig. 9 can be described.

- **The small CNN is the smallest network, not the fastest.** Its five-fold ensemble takes 29.5 MB, against 49.5 MB for AlexNet and 295 MB for VGG16-BN. It takes 2.2 s per fruit on 4 threads, though. AlexNet takes 0.27 s, ResNet-18 0.95 s and EfficientNet-B0 1.0 s, and only VGG16-BN is slower (7.8 s). The cause is that the small CNN runs its first convolutions at full 160 px resolution: 1.17 GMACs per view, more than ResNet-18.
- **The networks' test SSC MAE spans only 0.82–0.85 °Brix,** and none of the paired differences from the small CNN is significant (Table 3 and the architecture sweep). So the size and time axes separate the models far more than accuracy does. Every network beats every non-fine-tuned baseline (0.89–1.00).
- **Ensembling helps the small CNN most.** A single fold model has test SSC MAE 0.870 ± 0.025, the highest of the six networks (0.83–0.86). The five-fold ensemble brings this to 0.841. This is worth stating if Fig. S# is used.
- A single small-CNN model needs 5.9 MB and 0.46 s per fruit. For deployment, one model is a legitimate option at about +0.03 °Brix MAE.
