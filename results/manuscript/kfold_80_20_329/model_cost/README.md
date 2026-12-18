# Model size and inference cost (329-berry models)

Files: `model_cost.csv` (all numbers, with interquartile ranges), `hardware.json`, `code/bench_models.py` (timing, size, params), `code/flops.py` (MACs).

## Table (for the paper)

| Model | Parameters | Size on disk (MB) | GMACs / view | CPU, 1 thread (ms/image) | CPU, 4 threads (ms/image) | Per berry, 4 threads (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Small CNN (from scratch) | 1.47 M | 5.9 | 1.17 | 39 | 16 | 474 |
| AlexNet (fine-tuned) | 2.47 M | 9.9ᵃ | 0.32 | 11 | 5 | 71 |
| EfficientNet-B0 (fine-tuned) | 4.01 M | 16.4ᵃ | 0.20 | 27 | 17 | 182 |
| GoogLeNet (fine-tuned) | 5.61 M | 22.6ᵃ | 0.76 | 41 | 27 | 248 |
| ResNet-18 (fine-tuned) | 11.18 M | 44.8ᵃ | 0.93 | 35 | 14 | 158 |
| VGG16-BN (fine-tuned) | 14.73 M | 59.0 | 7.83 | 159 | 56 | 1692 |
| Frozen VGG16-BN features + ridge | 14.73 M (+ 3.6 k ridge) | 59.0ᵇ | 7.83 | 167 | 72 | 1601 |
| Colour/size features + ridge | 635 | 0.01 | – | 193ᶜ | 193ᶜ | 1049ᶜ |
| Colour/size features + random forest | 345 k tree nodesᵈ | 25.5 | – | 315ᶜ | 315ᶜ | 1173ᶜ |

Per-image columns are end-to-end: JPEG decode + resize to 160×160 + normalise + forward pass (+ ridge), median of 200 runs after 20 warm-up runs, batch = 1. Forward-only times are in the CSV; preprocessing adds only about 0–3 ms to the CNNs (within run-to-run noise on this shared machine). "Per berry" is the evaluation protocol: 6 photos × 4 test-time views (original, two flips, transpose) = 24 forward passes in one batch, plus decoding of the 6 photos.

ᵃ Checkpoint not kept from the architecture sweep; size is the fp32 state_dict saved from the same architecture (backbone + 5-output head), so it matches what the checkpoint would be.
ᵇ Public ImageNet VGG16-BN convolutional weights (frozen) + pickled ridge/scaler.
ᶜ Dominated by handcrafted feature extraction (segmentation + colour statistics in Python/scikit-image, ~190 ms per photo, single-threaded). The ridge prediction itself takes 0.9 ms; the forest 123 ms (5 forests × 500 trees, scikit-learn, 1 job). Per berry = features of 6 photos, median, predict.
ᵈ Random forest has no weights; the count is the total number of tree nodes across the 5 forests, refitted on the 263 development berries with the same CV grid as the paper.

Parameters include the 5-output regression head. GMACs are for one 160×160 view (torch FlopCounterMode, MACs = FLOPs/2).

## Hardware and software

Intel Xeon @ 2.10 GHz, 4 logical CPUs (cloud VM, shared), no GPU available, so no GPU timings. PyTorch 2.15.0, torchvision 0.29.2, Python 3.13, fp32, eager mode (no ONNX/TorchScript/quantisation). Times are indicative: the VM is shared, so expect roughly ±15% run to run (IQRs in the CSV), and absolute times will be lower on a modern laptop or with ONNX Runtime.

## Notes for the text

- The small CNN is the smallest network on disk (5.9 MB, 10× smaller than VGG16-BN), but not the cheapest to run: it keeps full 160 px resolution in its first convolution blocks, so it needs 1.17 GMACs per view, more than ResNet-18 (0.93) or EfficientNet-B0 (0.20). It is still ~3.5× faster than VGG16-BN (16 vs 56 ms per image on 4 threads).
- VGG16-BN (fine-tuned or frozen) is the most expensive model by far: 7.8 GMACs, ~1.6–1.7 s per berry with 24-view TTA on 4 CPU threads.
- The colour/size baselines are tiny models, but their hand-written feature extraction makes them slower per photo than every CNN except VGG.
- All models run in well under 2 s per berry on a 4-core CPU, i.e. all are feasible for on-device or in-browser use; model size (download) differs more than speed.

## Single model vs five-fold ensemble (added 2026-12-18)

The test metrics in the paper come from the five-fold ensemble, so Fig. 9 uses the ensemble's cost. `code/bench_ensemble.py` times one fruit (6 crops × 4 test-time views, one batch of 24) through one fold model and through all five, on 1 and 4 threads (same VM type, PyTorch 2.16). Results: `ensemble_timing.csv`, `ensemble_timing_hardware.json`. `code/plot_efficiency.py` combines them with the sizes above and the test MAEs into `efficiency_summary.csv` and draws Fig. 9. The methods text is in `../revision_2026_12/methods_2_7_benchmarking.md`.

| Network | Per fruit, 4 threads: 1 model / 5-fold ensemble (s) | Size: 1 model / ensemble (MB) |
|---|---:|---:|
| Small CNN | 0.46 / 2.16 | 5.9 / 29.5 |
| AlexNet | 0.06 / 0.27 | 9.9 / 49.5 |
| EfficientNet-B0 | 0.21 / 1.01 | 16.4 / 82.0 |
| GoogLeNet | 0.30 / 1.40 | 22.6 / 113 |
| ResNet-18 | 0.18 / 0.95 | 44.8 / 224 |
| VGG16-BN | 1.68 / 7.82 | 59.0 / 295 |
