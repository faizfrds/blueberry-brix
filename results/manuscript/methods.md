# Materials and Methods (draft)

Data version used for every number in this section and in the results tables: the 280-berry dataset (berries 1–250 and 301–330) and the retrained VGG16-BN checkpoint `blueberry-cv/retrain-280/vgg16_bn_280_best.pt` (training seed 0, run of 23 Nov 2026). This is not the earlier 50-berry pilot model that the demo web app still serves. Items marked **[confirm]** are details only the authors can supply.

## Fruit material and reference measurements

Individual blueberry fruit were harvested in five batches (labelled 7/22, 7/31, 8/4, 8/7 and 8/14) **[confirm cultivar(s), site, year and harvest dates]**. Each fruit was placed in a numbered Whirl-Pak bag. For each fruit we recorded fresh weight (g) on a balance **[confirm model, resolution]**, polar height (top to bottom, mm), and two equatorial diameters taken at right angles (side A and side B, mm) with digital calipers **[confirm]**. Soluble solids content (SSC, °Brix) was then measured on expressed juice with a refractometer **[confirm model, temperature compensation]**. Equatorial width was defined as the mean of side A and side B.

Berries 251–300 were excluded because their photographs were incomplete, leaving 280 fruit. Across these 280 fruit SSC was 9.49 ± 1.52 °Brix (mean ± SD; range 5.5–15.0), weight 2.34 ± 0.75 g (0.77–5.33), height 11.16 ± 1.02 mm (7.92–13.97) and width 17.76 ± 1.87 mm (12.80–24.62). For two pairs of fruit (18/19 and 28/29) the recorded weights are inconsistent with their dimensions (residuals of 0.5–0.95 log units from a weight–size allometric fit across all fruit), which suggests the weights were transposed when they were recorded. These four weights were left out of training and evaluation; all of their other measurements were used. **[confirm against lab notebook]**

## Image acquisition

Each fruit was photographed about six times with an iPhone 13 (Apple Inc., Cupertino, CA, USA; 3024 × 4032 px, HEIC), turning the fruit between shots to show different faces. The photographs were taken on a light, uniform background under **[confirm lighting]**, with the fruit's numbered bag on the left and a colour checker card on the right of each frame. In total there were 1,680 photographs (six per fruit, except fruit 81 with five and fruit 92 with seven). Photographs were assigned to fruit by sorting each batch by EXIF capture time and grouping consecutive images. The assignment was checked against the handwritten bag numbers visible in the photographs, which identified and corrected one swapped pair (fruit 314/315).

## Image preprocessing

Images were decoded from HEIC and, for automated localisation, downscaled to 576 px width. The colour checker card and the fruit were found by thresholding on brightness and saturation, followed by morphological opening, closing and hole filling and connected-component labelling. The card was identified as the largest tall, rectangular, high-fill component. The fruit was identified as the near-round component closest to the left edge of the card and level with it. When the fruit was not detected in a view, its box was set to the median box of the same fruit's other views.

Because the camera-to-fruit distance varied, every crop was scaled from the card: a square crop with side 0.7865 × the card's height in pixels was cut from the full-resolution image, centred on the fruit, and resized to 256 × 256 px (Lanczos). One pixel therefore corresponds to about the same physical distance in every crop, so absolute fruit size is preserved in the image. For the network, crops were resized to 160 × 160 px and normalised with the ImageNet channel means and standard deviations.

## Data partitioning

The 280 fruit were split at the fruit level into training (196 fruit, 1,176 images), validation (28 fruit, 168 images) and test (56 fruit, 336 images) sets, a 70/10/20 split. All photographs of a fruit were placed in the same set, so no fruit contributes images to more than one set. The split was stratified by harvest batch and SSC tertile, and each batch is represented in the same 70/10/20 proportion in every set. Set summaries (mean ± SD) were: SSC 9.54 ± 1.56, 9.41 ± 1.39 and 9.37 ± 1.45 °Brix, and width 17.79 ± 1.81, 17.94 ± 1.82 and 17.58 ± 2.10 mm, for training, validation and test respectively. The fruit IDs in each set are listed in `retrain-280/split.json`.

## Model architecture

We used VGG16 with batch normalisation (VGG16-BN; Simonyan and Zisserman, 2015), initialised with ImageNet-1k weights from torchvision. The convolutional feature extractor was kept as is: 13 3 × 3 convolutional layers in five blocks (64, 128, 256, 512 and 512 filters), each convolution followed by batch normalisation and ReLU, with 2 × 2 max pooling after each block. With a 160 × 160 input the final feature map is 5 × 5 × 512. The original fully connected classifier was replaced by global average pooling (512 features), dropout (p = 0.3) and one linear layer with five outputs: SSC, fresh weight, height, side A and side B. Width was computed as the mean of the side A and side B outputs. Each target was standardised to zero mean and unit variance using training-set statistics, and outputs were transformed back to physical units for evaluation. The model has about 14.7 M parameters.

## Training

The whole network was fine-tuned end to end for 30 epochs with AdamW (weight decay 1 × 10⁻⁴) and a batch size of 32. The new output layer used a peak learning rate of 1 × 10⁻³ and the pretrained layers 1 × 10⁻⁴ (0.1×), both on a one-cycle schedule. The loss was the Smooth L1 (Huber, β = 1) loss on the standardised targets, averaged over the five outputs with SSC weighted 2× because it was the primary and most difficult target. Masked weight values (see above) were excluded from the loss. The random seed was 0.

To reduce overfitting, training images were augmented on the fly with random rotation (±180°), translation (up to 12% of the image side), horizontal and vertical flips, colour jitter (brightness 0.15, contrast 0.10, saturation 0.05, hue 0.01) and, with probability 0.2, Gaussian blur (3 × 3 kernel, σ 0.1–1.0). Random scaling and zooming were deliberately not used, because the card-referenced pixel scale carries the size information. Validation and test images were not augmented.

Training ran on CPU (4 threads; about 3 min per epoch) with PyTorch 2.x and torchvision.

## Model selection and inference

Every second epoch the model was evaluated on the validation fruit only. The checkpoint with the lowest validation score S = 2(1 − R²_SSC) + (1 − R²_weight) + (1 − R²_height) + (1 − R²_width) was kept. The test fruit were predicted once, after training had finished, with this checkpoint.

At inference each photograph was scored four times (original, horizontal flip, vertical flip and transpose) and the outputs were averaged. A fruit's prediction was the mean over all of its photographs. All metrics are computed per fruit (one prediction against one reference value), not per image.

## Baseline models

To measure the value added by the fine-tuned network, we evaluated four simpler models on exactly the same fruit-level split, the same crops and the same targets. None of them used the validation or test fruit for tuning.

1. **Training mean.** Predicts the training-set mean of each trait for every fruit.
2. **Handcrafted colour and size features + ridge regression.** The fruit was segmented in each 256 px crop (thresholds relative to the background brightness and on saturation, morphological clean-up, and the connected component nearest the centre). From each photograph 43 features were extracted: size and shape (area, equivalent diameter, major and minor axis lengths, perimeter, eccentricity, solidity, all in card-scaled pixels), colour (mean, SD and 10th/50th/90th percentiles of R, G and B; mean, SD and 10th/90th percentiles of CIELAB L\*, a\* and b\*; circular mean hue; mean saturation and value) and the fractions of fruit pixels that were green, red, blue or dark. Features were summarised per fruit by the median over its photographs and standardised. The ridge penalty was chosen separately for each trait by 5-fold cross-validation on the 196 training fruit (α grid 10⁻³–10³).
3. **Handcrafted features + random forest.** The same per-fruit features, a 500-tree random forest, with `max_features` ∈ {0.2, 0.4, 0.7, 1.0} and `min_samples_leaf` ∈ {1, 3, 5, 10} chosen by 5-fold cross-validation (MAE) on the training fruit.
4. **Small CNN trained from scratch.** Ten 3 × 3 convolutional layers in five blocks (32, 64, 128, 128 and 256 filters, each convolution followed by batch normalisation and ReLU, 2 × 2 max pooling per block), global average pooling and the same dropout and five-output head (about 1.5 M parameters), randomly initialised. Training used the same pipeline, loss, augmentation, validation-based checkpoint selection and test-time averaging as VGG16-BN, with a single learning rate of 1 × 10⁻³ for all layers and 60 epochs, because a randomly initialised network needs more updates.
5. **Frozen ImageNet VGG16-BN features + ridge (transfer without fine-tuning).** 512-dimensional global-average-pooled features from the ImageNet VGG16-BN, with no fine-tuning, the same 160 px input and four-view averaging, averaged per fruit. A ridge penalty for each trait was chosen by 5-fold cross-validation on the training fruit.

Scripts: `manuscript/code/`.

## Evaluation metrics and statistics

For each trait and set we report the coefficient of determination R² = 1 − Σ(ŷ − y)² / Σ(y − ȳ)², computed against the mean of that set (so a constant prediction scores ≤ 0), together with the mean absolute error (MAE) and the root-mean-square error (RMSE) in the trait's units. 95% confidence intervals come from 2,000 bootstrap resamples of fruit within each set (percentile method). To compare a baseline with VGG16-BN, we bootstrapped the paired per-fruit difference in absolute error (baseline − VGG16-BN) over the same resamples. We report its mean, its 95% CI and the share of resamples in which VGG16-BN had the lower MAE. Bias was computed as the mean residual (predicted − measured), and the slope of residual on measured value summarises regression toward the mean.

Because the validation set was used for checkpoint selection, the test set is the primary unbiased estimate. Validation metrics are reported for completeness but are slightly optimistic.
