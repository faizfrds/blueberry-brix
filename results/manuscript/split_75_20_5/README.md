# Rerun with a 75/20/5 split

This folder holds the same analysis as the parent `manuscript/` package, rerun on a new 75/20/5 train/validation/test split. The parent package (70/10/20 split, `retrain-280/split.json`) has not been changed.

- **Data:** the same 280-berry dataset, crops, labels and masked weights as the parent package.
- **Split:** `split_75_20_5.json` (also copied to `retrain-280/`). It has 210 train, 56 validation and 14 test berries, with about 1,260, 336 and 84 photos. The split was made by `make_split.py`, seed 0, and is stratified by harvest batch and Brix. The berries were sorted by batch and Brix, cut into 14 blocks of 20, and each block was assigned 15/4/1 at random.
  - Test berries: 16, 19, 40, 52, 112, 133, 140, 157, 175, 208, 215, 230, 319, 321.
  - Set summaries (mean ± SD): SSC 9.53 ± 1.50, 9.37 ± 1.56 and 9.46 ± 1.74 °Brix; width 17.87 ± 1.87, 17.51 ± 1.79 and 17.16 ± 2.04 mm.
- **Models:**
  - VGG16-BN was retrained from ImageNet weights with the identical recipe: seed 0, 30 epochs, the same hyperparameters and validation-only checkpoint selection. The best validation score came at epoch 22.
  - The small CNN was trained from scratch for 60 epochs; its best epoch was 58.
  - The feature ridge, random forest and frozen-VGG ridge baselines were refit with 5-fold CV inside the 210 training berries.
  - The test set was predicted once per model.

## VGG16-BN results (95% bootstrap CI)

| Trait | Test, n = 14: R² / MAE | Validation, n = 56: R² / MAE | Old split test, n = 56: R² / MAE |
|---|---|---|---|
| SSC (°Brix) | 0.67 (0.31 to 0.79) / 0.79 (0.51 to 1.10) | 0.45 (0.22 to 0.60) / 0.89 (0.71 to 1.09) | 0.46 / 0.81 |
| Fresh weight (g) | 0.99 / 0.07 | 0.97 / 0.08 | 0.95 / 0.15 |
| Height (mm) | 0.91 / 0.31 | 0.83 / 0.28 | 0.72 / 0.46 |
| Width (mm) | 0.97 / 0.32 | 0.93 / 0.37 | 0.92 / 0.49 |

Full tables are in `tables/results_tables.md`, and the figures are in `figures/`. Both have the same layout as the parent package.

## How to read this

1. **The 14-berry test set is too small to tell the two splits apart.** Test SSC R² of 0.67 looks much better than the old 0.46, but its CI runs from 0.31 to 0.79. SSC MAE is essentially the same (0.79 vs 0.81 °Brix). On the 56 validation berries, which form a larger sample, SSC R² is 0.45, in line with the old split. **Do not report the jump to 0.67 as an improvement.**
2. **Size got better on both sets, not only on test.** Weight MAE 0.07 to 0.08 g (was 0.15), and width MAE 0.32 to 0.37 mm (was 0.49).
   - The systematic under-prediction mostly went away. Width bias is −0.13 mm on test and −0.23 mm on validation, against −0.35 mm before.
   - So the size bias in the old model was largely a property of that particular training run and split, not of VGG16-BN.
3. **Baselines (tables 2 and 3):**
   - **SSC:**
     - VGG16-BN and the small CNN are tied (test MAE 0.79 vs 0.74; validation 0.89 vs 0.95). Neither difference is significant.
     - VGG16-BN beats the colour-feature ridge clearly on validation (ΔMAE 0.19, CI 0.08 to 0.31) and the random forest narrowly (0.10, CI 0.00 to 0.20).
     - On test, every SSC comparison except the training mean has a CI that crosses zero, because n = 14.
   - **Size:**
     - VGG16-BN is now about level with the handcrafted ridge and the small CNN.
     - The card-calibrated feature ridge is still the best or tied best for width (validation MAE 0.26 vs 0.37 mm, significant).
   - **The conclusion is the same as with the old split.** CNN image features beat colour statistics for SSC. There is no evidence that ImageNet fine-tuning beats a small CNN, and simple geometric features are enough for size.
4. **Test-set use:**
   - The audit in `../test_set_audit.md` applies unchanged: selection was on validation only.
   - 3 of the 14 test berries (16, 19, 40) are from the 50-berry pilot, which fixed the architecture and hyperparameters.
   - Berry 19's weight is masked, so weight test n = 13.

## Which split to use in the paper

- The 70/10/20 split gives a much more precise test estimate (n = 56).
- A 5% test set gives a CI on SSC R² about 0.5 wide. Reviewers commonly flag a test set that small.
- If 75/20/5 is kept, report validation and test side by side and state the test n clearly. A 75/5/20 split (large test, small validation) or 5-fold cross-validation would give tighter numbers.

## If this split is adopted, methods.md changes

- Data partitioning: "training (210 fruit, ~1,260 images), validation (56 fruit, 336 images) and test (14 fruit, 84 images), a 75/20/5 split … stratified by harvest batch and SSC (blocks of 20 fruit sorted by batch and SSC, 15/4/1 assigned at random within each block)". Use the set summaries above and the file `split_75_20_5.json`.
- Baselines: replace "196 training fruit" with "210 training fruit".
- Masked weights: on this split, berry 19 is in the test set; berries 18, 28 and 29 are in training.
- Architecture, training, augmentation, selection and metrics text is unchanged.

## Files

- `tables/`, `figures/`: same names as the parent package.
- `predictions/`: per-berry predictions for every model.
- `models/`: VGG16-BN and small CNN checkpoints, args, training logs and normalisation stats.
- `make_split.py`: the script that drew the split.
- `tables75.py`: `tables.py` with the footnote changed for this split. The other scripts are in `../code/`.
