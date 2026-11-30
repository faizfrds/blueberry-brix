# Was the test set used for model selection or tuning?

Short answer: **no, not directly, for the 280-berry model reported in the manuscript.** There is one indirect overlap with the earlier 50-berry pilot, which should be disclosed. It is quantified below and does not change the conclusions.

Evidence comes from `retrain-280/train.py`, `args.json`, `log.jsonl`, `final.json`, `seed1/`, the pilot code in `pretrained/`, and the project thread in which the model was trained.

## What was checked

| Question | Finding | Evidence |
|---|---|---|
| Which data chose the checkpoint (epoch)? | Validation only. Every 2nd epoch the model is scored on the 28 validation berries, and the checkpoint with the best validation score is saved. | `train.py`: the `evaluate(sp['val'])` call in the training loop. `log.jsonl` has validation metrics only, with no test entries. |
| When were test berries first predicted? | Once, after training ended, with the saved best-on-validation checkpoint. | `train.py`: the final loop over `['val','test']` after `load_state_dict(best.pt)`. |
| Was the test set used for early stopping, LR schedule or loss weights? | No. The epoch count is fixed (30), the one-cycle schedule is fixed, and the loss weights are fixed in code. | `args.json`, `train.py` |
| Normalisation statistics | Computed from training berries only. | `train.py` (`tr_lab=lab.loc[sp['train']]`), `norm.json` |
| Leakage between images of one berry | None. The split is by berry, and all ~6 photos of a berry are in the same set. | `split.json`, `DS` class filters on berry ID |
| Were several configurations compared on the test set? | Only one configuration (VGG16-BN, 160 px, settings in `args.json`) was trained on the 280 berries, plus a second seed. No other 280-berry runs exist in project files or in the training thread. | `retrain-280/`, project thread "Retrain Brix and size model on new data" |
| Seed choice (seed 0 vs seed 1) | Seed 0 was kept after both seeds' test scores had been seen. On **validation**, seed 0 also has the better combined selection score S (1.23 vs 1.31; SSC R² 0.61 vs 0.59, width 0.92 vs 0.88, weight 0.96 vs 0.93, though height is 0.66 vs 0.70), so a validation-only rule picks the same model. Both seeds are reported, for transparency. | `final.json`, `seed1/final.json` |
| Baselines in this manuscript | All hyperparameters were tuned by 5-fold CV inside the 196 training berries (feature models, frozen-feature ridge), or by the same validation-based checkpoint rule (small CNN). The test set was only predicted. | `manuscript/code/` |

## The indirect overlap: architecture and hyperparameters came from the pilot

The backbone (VGG16-BN), the input size (160 px), the learning rates (1e-3 head, 0.1× backbone) and the head design were carried over from the earlier 50-berry pilot (`pretrained/`). In that pilot, ResNet-50, DenseNet-121 and VGG16-BN were compared on 6 random berry splits using **both** validation and test berries (`pretrained/finetune.py` logs both; `pretrained/runs/summary.csv`). VGG16-BN was chosen from those averages.

The pilot used berries 1–50. Of the current test set, 10 of 56 berries (13, 15, 18, 19, 24, 30, 31, 41, 48, 49) are from 1–50, as are 5 of 28 validation berries. The design choices were therefore informed partly by data that now appear in the test set. The final model was not trained on them, and no choice was made using the 280-berry test results.

**Sensitivity check.** On the 46 test berries outside 1–50, which played no role in any decision, the results are essentially the same as on all 56:

| Trait | All 56 test: R² / MAE | 46 never-seen test: R² / MAE |
|---|---|---|
| SSC (°Brix) | 0.46 / 0.81 | 0.38 / 0.81 |
| Weight (g) | 0.95 / 0.15 | 0.94 / 0.15 |
| Height (mm) | 0.72 / 0.46 | 0.70 / 0.47 |
| Width (mm) | 0.92 / 0.49 | 0.91 / 0.52 |

MAE does not change. The lower SSC R² on the 46 berries mostly reflects the smaller SSC spread in that subset, not larger errors.

## What I could not fully verify

- The script that drew the 70/10/20 stratified split was not saved, only its output (`split.json`). The per-batch counts are exactly 70/10/20 in every batch, which is consistent with stratification by batch.
- I can confirm from files and the thread that only one 280-berry configuration was trained and evaluated. I cannot rule out short smoke-test runs during pipeline setup that left no files. The thread describes the pipeline as "smoke-tested" before the main run, and nothing suggests those runs scored the test set.

## Suggested wording for the manuscript

> Model selection used only the validation set: the network was evaluated on the validation fruit every second epoch and the checkpoint with the best validation score was retained. The test fruit were predicted once, after training was complete. The backbone and main hyperparameters were fixed beforehand from a pilot study on 50 fruit (fruit 1–50), ten of which are in the present test set. Excluding those ten fruit did not change test MAE for any trait (Table S2).
