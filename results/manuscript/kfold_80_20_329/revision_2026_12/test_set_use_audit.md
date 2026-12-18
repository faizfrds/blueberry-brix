# Did the held-out test results influence any modelling decision? (329-berry analysis)

Audit for the revision of Sections 2.4.3, 2.5.5 and 2.5.6, written 2026-12-18. It checks the claim in the current draft that "the test fruit were not used for training, model selection or hyperparameter tuning" against what was actually done, using the training scripts, each run's `args.json` and `log.jsonl`, the package READMEs and the project history. An earlier audit of the 280-berry VGG16-BN model is in `../../test_set_audit.md`.

## Short answer

- **No fitted quantity used the test fruit.** Weights, target normalisation statistics, checkpoint (epoch) selection, the small-CNN settings search, the baselines' inner-CV hyperparameters and the classification cut points all used development fruit only. The test fruit were predicted by the final fold models after training was finished.
- **But the test results were looked at several times during the project, and three study-design choices were made after earlier test results were known.** None of them chose a model by its test score, but "the test set was scored only once" is not accurate as a description of the whole project. The draft should say the test set was *never used to fit or select* a model, and disclose the repeated look (suggested wording at the end).

## What was checked

| Step | Data that decided it | Test fruit involved? |
|---|---|---|
| Test set membership (66 fruit) | 56 fruit drawn from the first 280 by harvest batch × SSC tertile (2026-11-23), before any model was trained on them; 10 from the last batch, one per block of five after sorting by SSC | No model results involved |
| Target standardisation | Training folds of each fold model (`norm.json`) | No |
| Checkpoint (epoch) selection | Held-out CV fold, every 2nd epoch (`log.jsonl` has no test entries) | No |
| Small-CNN settings search (4 configurations) | Held-out folds 1 and 2 only (105 fruit); test scored after the search ended | No |
| Pretrained networks' recipe (lr 10⁻³ / 10⁻⁴, 30 epochs, 160 px, head) | Carried over from the 50-fruit pilot (see below); not tuned in this study | Indirectly (pilot) |
| Feature and frozen-feature baselines | Inner 5-fold CV inside each outer fold's training fruit | No |
| Classification cut points | Development fruit (263) | No |
| Masked reference values (7 values) | Physical plausibility of the reference data (weight vs. dimensions; impossible heights). Not model residuals | Two masked values (weights of fruit 18, 19) are test fruit, but the decision used the measurements only |
| Number of folds (k = 5) | Fixed before the k-sweep; the k-sweep (which also reported test MAE) did not change it | No |
| Random seed | Fixed at 0 for every 329-berry run | No |

## Where earlier test results were known before a decision

1. **The partitioning scheme.** Three designs were run on the 280-fruit data before the final one: a 70/10/20 split, a 75/20/5 split (only 14 test fruit) and 80/20 with 5-fold CV. The first and the last used the same 56 test fruit that are in today's test set, and test metrics were computed for every design. The 80/20 + 5-fold design was adopted because the single validation sets were small (28 fruit) and the 14-fruit test set too small to be informative, not because it scored better: VGG16-BN test SSC MAE was 0.78–0.81 °Brix under all three designs. The final test set kept those 56 fruit and added 10 from the new batch.
2. **Choosing the small CNN as the main model (2026-12-01).** By then both the small CNN's and VGG16-BN's test and CV results on the 280-fruit data were known. The decision rested on CV (VGG16-BN ahead in SSC R² in 5/5 folds by small margins, ΔMAE not significant; small CNN better for size) and on model size. On the test set the two were also tied, so the test result did not favour the chosen model, but it was visible.
3. **The pretrained recipe and the VGG16-BN backbone came from the 50-fruit pilot,** which compared ResNet-50, DenseNet-121 and VGG16-BN using both validation and test fruit of six random splits. Ten of the current 66 test fruit (13, 15, 18, 19, 24, 30, 31, 41, 48, 49) were in that pilot. Excluding them did not change the 280-fruit VGG16-BN's test MAE for any trait (`../../test_set_audit.md`). The main model (small CNN) did not come from the pilot.

Results that reported test metrics but changed nothing: the architecture sweep, the learning curve, the k-sweep, the classification analysis and the VGG16-BN rerun on 329 fruit. All used fixed recipes, and no setting was changed after them.

## Two smaller points to keep in the text

- Folds 1 and 2 were used both for the settings search and as two of the five final fold models, so CV metrics are slightly optimistic (already stated in 2.4.3).
- The "about 0.05 °Brix run-to-run variation" threshold in 2.6.5 comes from the pilot's repeated splits, which used test fruit of those splits. It is a tolerance for interpreting differences, not a model choice, but cite it as preliminary work.

## Suggested wording (replaces the last sentence of "Test set" in 2.4.3)

> The test fruit were never used to fit, tune or select any model: network weights, normalisation statistics, checkpoints, hyperparameters and classification thresholds were all determined from the development set, and the test fruit were predicted only by the final fold models. The same 56 of the 66 test fruit were held out throughout the study, including in preliminary analyses with single training/validation splits; their test results were therefore known when the final partitioning scheme and the primary model were chosen. Both choices were based on development-set (cross-validation) results, and neither changed the test set. The training recipe of the ImageNet-pretrained networks was carried over from a pilot study on 50 fruit, 10 of which belong to the present test set; excluding these 10 fruit did not change test MAE (Table S#).

And in 2.5.6, replace "The test fruit were predicted only once, after all training, checkpoint selection and hyperparameter choices were final." with:

> Test predictions were computed only after training, checkpoint selection and hyperparameter choices for that model were final, and test results were never used to revise a model.
