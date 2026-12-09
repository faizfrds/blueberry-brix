# Which k for k-fold CV? (small CNN, k = 2–10)

Same 329-berry data as `../README.md`: the same 263 development berries and the same 66 held-out test berries (`../kfold_329.json`), with the same label masks.

## Bottom line

- **The lowest SSC error came at k = 9.** CV MAE was 0.873 °Brix and test MAE was 0.846.
- **k = 7, 9 and 10 are tied.** Their CV MAE differs by less than 0.001.
- **Only k = 2 is significantly worse.** Against k = 9, its CV MAE is 0.052 higher (Holm p = 0.005) and its test MAE is 0.047 higher (Holm p = 0.02).
- **Every k from 3 to 10 is statistically indistinguishable from the best** after correcting for multiple comparisons.
- **The paper's k = 5 is not significantly different from k = 9.**
  - CV: ΔMAE −0.022 for k = 9 (95% CI −0.044 to 0.000), Holm p = 0.14.
  - Test: ΔMAE −0.009 (CI −0.024 to 0.008), Holm p = 0.97.
- **Size traits show no pattern with k.**
  - Width MAE is 0.34–0.37 mm on test and 0.36–0.39 mm on CV.
  - Weight and height MAE are flat.
- **The small trend that does exist comes from training-set size, not from k itself.**
  - Each fold model trains on (k−1)/k of the 263 berries, from 131 berries at k = 2 to 236 at k = 10.
  - Error falls by about 0.06 °Brix per doubling of training berries on CV (CI 0.03–0.08), and by about 0.05 on test (CI 0.02–0.08).
  - This matches the earlier learning curve (`../arch_sweep_lc/`).
  - Above roughly 200 training berries (k ≥ 4–5), the gain is within noise.
- **k = 1 is not a valid k-fold CV.** With one fold, no berries are held out, so nothing can be scored.
  - The nearest equivalent is a single 80/20 split, which is one fold of k = 5.
  - Its SSC MAE varied from 0.78 to 1.03 (SD 0.07) across the 10 folds from the two k = 5 splits.
  - So a single split is far noisier than the differences between k settings.

**Suggested wording for the manuscript:** "The number of folds had no practically meaningful effect on accuracy for k ≥ 3. Only 2-fold CV, where each model saw half of the development berries, was significantly worse. We report 5-fold CV."

## Results (mean of 2 random Brix-stratified fold splits per k)

| k | Train berries per fold | CV SSC MAE (SD across splits) | CV SSC R² | Test MAE, k-model ensemble | Test R² | Test MAE, single fold model (mean) | CV width MAE (mm) | Test width MAE (mm) |
|---|---|---|---|---|---|---|---|---|
| 2 | 131 | 0.925 (0.012) | 0.41 | 0.893 | 0.36 | 0.918 | 0.381 | 0.365 |
| 3 | 175 | 0.892 (0.020) | 0.45 | 0.858 | 0.39 | 0.864 | 0.369 | 0.367 |
| 4 | 197 | 0.902 (0.005) | 0.44 | 0.864 | 0.38 | 0.880 | 0.368 | 0.358 |
| 5 | 210 | 0.895 (0.002) | 0.45 | 0.854 | 0.39 | 0.867 | 0.369 | 0.351 |
| 6 | 219 | 0.879 (0.001) | 0.46 | 0.866 | 0.37 | 0.884 | 0.360 | 0.344 |
| 7 | 225 | 0.873 (0.002) | 0.47 | 0.849 | 0.39 | 0.865 | 0.371 | 0.341 |
| 8 | 230 | 0.886 (0.009) | 0.46 | 0.854 | 0.39 | 0.865 | 0.364 | 0.350 |
| **9** | 233 | **0.873** (0.012) | 0.46 | **0.846** | **0.40** | 0.862 | 0.366 | 0.342 |
| 10 | 236 | 0.873 (0.005) | 0.46 | 0.847 | 0.40 | 0.861 | 0.385 | 0.352 |

![SSC MAE vs k](fig_k_sweep_brix_mae.png)

### Significance tests

All tests are berry-level. Each berry's absolute SSC error is averaged over the two splits, then compared between k settings on the same berries (n = 263 for CV, n = 66 for test).

- **Friedman test across all 9 k:** CV p = 0.011, test p = 0.001. The k settings are not all identical, and k = 2 drives most of this.
- **Seed-level Friedman test** (the 2 splits as blocks): p = 0.11.
- **Pairwise comparisons:** Wilcoxon signed-rank tests with Holm correction, plus paired bootstrap 95% CIs (5,000 berry resamples). Each k is compared against the best k (9) and against the paper's k (5).
  - Against k = 9, only k = 2 is significant: CV Holm p = 0.005, test Holm p = 0.02.
  - The next smallest Holm p is 0.12.
  - Against k = 5, nothing is significant after correction.
  - Full results are in `pairwise_cv.csv` and `pairwise_test.csv`.
- **Caveat on CV comparisons:** CV estimates for different k are not a pure model comparison. Each k uses different validation folds, and each fold's checkpoint is chosen on its own validation fold, as in the main paper.
- **The test-set comparison is the clean one,** because all 66 test berries are the same for every k. It gives the same answer: only k = 2 is worse.

## Protocol

- **Model:** the small CNN with the same settings as the main paper (lr 1e-3, AdamW, one-cycle schedule, Brix loss weight 2, dropout 0.3, 160 px input, the same augmentation types, checkpoint chosen on the held-out fold, 4-way TTA, berry-level averaging).
- **Folds:** for each k and split seed, the 263 development berries were sorted by Brix and dealt into k folds in blocks, giving Brix-stratified folds. There were 2 split seeds × 9 values of k = 108 fold models in total.
- **Test predictions:** for each k and seed, the test prediction is the mean of the k fold models.
- **Differences from the paper run** (needed for CPU-only compute; identical across all k, so the comparison is fair):
  - 30 epochs instead of 60;
  - bf16 mixed precision with channels-last;
  - crops pre-resized to 160 px, then augmented on the batch;
  - hue jitter (±0.01) dropped.

  Absolute numbers are close to the paper's (k = 5: CV 0.895 here against 0.88 in the paper, test 0.854 against 0.84).
- **Code:** `code/kcv.py` (training), `code/analyze.py` (tables and tests), `code/plot_k.py` (figure), `code/worker.sh` and `code/start.sh` (job queue).
- **Per-fold outputs:** `runs/k{k}_s{seed}/` in the project files (blueberry-cv/manuscript/kfold_80_20_329/k_sweep/), not in the repo.
