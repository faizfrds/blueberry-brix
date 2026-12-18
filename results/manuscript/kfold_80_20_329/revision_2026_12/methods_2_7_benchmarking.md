# 2.7. Computational benchmarking

Model size and prediction time were measured for every model in Fig. 9, using the same inference procedure that produced the reported predictions.

**Hardware and software.** All measurements were made on one cloud virtual machine: Intel Xeon processor at 2.10 GHz with 4 logical CPUs and 15 GB RAM, no GPU, running Linux. The software was Python 3.13, PyTorch 2.16 and torchvision 0.29 for the networks, and scikit-learn and scikit-image for the baselines. Networks ran in 32-bit floating point in eager mode, with no TorchScript, ONNX, quantisation or pruning, in evaluation mode and without gradient computation.

**What was timed.** Prediction time is the wall-clock time to predict one fruit, from its six stored photographs to the five predicted traits. This covers three steps:
1. **Preprocessing.** Each 256 × 256 px colour-card-scaled crop (Section 2.4.1) was JPEG-decoded, resized to 160 × 160 px and normalised. Locating the fruit and card in the original photograph and cutting the crop were not timed, because they are identical for every model.
2. **Test-time augmentation.** Each photograph was presented in four orientations (original, horizontal flip, vertical flip and transpose), so 24 images per fruit were passed through each network as one batch.
3. **Ensembling.** The 24 outputs were averaged to a fruit-level prediction for each of the five fold models, and the five predictions were averaged (Section 2.5.6). Preprocessing was done once per fruit and shared by the five models.

For the frozen VGG16-BN + ridge baseline, the five fold models share the same frozen ImageNet backbone. One backbone pass per fruit was therefore timed, and the five ridge predictions (each under 1 ms) were added. For the colour-feature baselines, time includes handcrafted feature extraction from the six photographs (segmentation and colour statistics, single-threaded Python, about 0.17 s per photograph), the per-fruit median and the five fold models' predictions.

**Repetitions.** Each configuration was run 5 times as warm-up and then timed 30 times on 4 CPU threads and 10 times on 1 thread (`torch.set_num_threads`). The median is reported and the interquartile range is given in Table S#. The 4-thread median is used in Fig. 9. On this shared virtual machine, repeated measurements varied by about ±10%. The small CNN and VGG16-BN were timed with their five trained fold checkpoints. Checkpoints of the other pretrained networks were not kept, so five copies of the same architecture were timed; a forward pass costs the same whatever the weight values.

**Model size.** Size is the size on disk of the fp32 weights (PyTorch `state_dict`, or the pickled scikit-learn models for the baselines), including the regression head. Sizes in Fig. 9 are for the complete five-fold ensemble: five times the single-model size for the networks and feature baselines. The frozen VGG16-BN + ridge ensemble stores one copy of the backbone plus five ridge models. Parameter counts and multiply-accumulate operations per 160 px view are reported for a single model in Table S#.

**Single model versus ensemble.** The test metrics reported throughout are for the five-fold ensemble, so Fig. 9 reports the ensemble's cost. Table S# and Fig. S# also give the cost and the test MAE of a single fold model, which is the relevant figure if only one model is deployed.

| Model | Size, 1 model / ensemble (MB) | Time per fruit, 4 threads, 1 model / ensemble (s) | Time per fruit, 1 thread, ensemble (s) | Test SSC MAE, ensemble (°Brix) |
|---|---|---|---|---|
| Small CNN (from scratch) | 5.9 / 29.5 | 0.46 / 2.16 | 5.73 | 0.84 |
| AlexNet | 9.9 / 49.5 | 0.06 / 0.27 | 0.75 | 0.85 |
| EfficientNet-B0 | 16.4 / 82.0 | 0.21 / 1.01 | 2.68 | 0.85 |
| GoogLeNet | 22.6 / 113 | 0.30 / 1.40 | 4.54 | 0.83 |
| ResNet-18 | 44.8 / 224 | 0.18 / 0.95 | 2.83 | 0.82 |
| VGG16-BN | 59.0 / 295 | 1.68 / 7.82 | 22.6 | 0.83 |
| Frozen VGG16-BN + ridge | 59.0 / 59.0 | 1.68 / 1.68 | 4.58 | 0.89 |
| Colour features + random forest | 25.5 / 128 | 1.17 / 1.67 | 1.67 | 0.89 |
| Colour features + ridge | 0.01 / 0.05 | 1.05 / 1.05 | 1.05 | 1.00 |

---

### Notes for Fa (not for the paper)

- **This replaces the earlier timing table** (`../model_cost/README.md`, 2026-12-09). That table timed one model, and its per-image numbers were for a single view with batch size 1. Single-model per-fruit times from the new run agree with the old ones within about 10%; for example, the small CNN takes 0.46 s now and took 0.47 s before.
- **Feature-baseline times are from the earlier run** on the same machine type (PyTorch is not involved), with the four extra ensemble predictions added. The random forest's predict step is 0.12 s for all five traits.
- **Sizes of AlexNet, EfficientNet-B0, GoogLeNet and ResNet-18** come from saving the architecture's state_dict, because their checkpoints were not kept. That gives the same file size as a trained checkpoint.
- **The two VGG16-BN numbers in the "1 model" column are identical** because the frozen baseline uses the same backbone.
- All numbers are in `../model_cost/efficiency_summary.csv` and `../model_cost/ensemble_timing.csv`, and the hardware record is in `../model_cost/ensemble_timing_hardware.json`.
