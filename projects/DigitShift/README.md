# DigitShift
A reproducible test of how an 8×8 handwritten-digit classifier responds when the same digit moves one pixel. Runs on CPU with scikit-learn's bundled digits dataset.

## Run
From the extracted project folder, using Python 3.11–3.13:
```sh
python -m pip install -r requirements.txt
python digitshift.py baseline
python digitshift.py evaluate
python digitshift.py robustness
python digitshift.py by-digit
python digitshift.py confusion
python digitshift.py compare
python digitshift.py paired-intervals
python digitshift.py predict --image example.json
python digitshift.py predict --image example.json --views
python -m unittest -v
```
The first command after installation measures baseline validation performance. Evaluation prints validation and held-out results for both models. Prediction trains the augmented model and accepts an 8×8 JSON matrix with black background (0) and foreground intensities up to 16.

## Experiment
Split 1,797 original images into 1,078 training, 359 validation, and 360 held-out test images, stratified by digit with seed 42. Normalize intensities by dividing by 16. Fit a multinomial logistic regression. Validate on original images and on four one-pixel translations. Translations crop at the boundary and fill new pixels with zero. The baseline recognized 344/359 clean validation digits but only 608/1,436 translated views.

The revised training set includes the original and four shifted views per training image (5,390 training examples). Model type and settings stay the same. Each split contains distinct original images. Shifted views of one digit are correlated. The test estimates performance on this exact family of transformations.

| Held-out slice | Baseline correct | Augmented correct |
|---|---:|---:|
| Clean | 344/360 | 311/360 |
| Left | 147/360 | 298/360 |
| Right | 137/360 | 283/360 |
| Up | 158/360 | 247/360 |
| Down | 156/360 | 256/360 |

Augmentation gains 486 correct predictions across 1,440 shifted views and loses 33 across 360 centered images. Under a deployment mix with equal frequencies for all four shift directions, the measured tradeoff favors augmentation when more than about 21.4% of inputs are shifted. Real input frequencies would need to be measured.

The included example is the first held-out image, labeled 9. The augmented classifier predicts 7. This is a reproducible failure case. See results.json for all raw counts.

Use `robustness` to count original digits that remain correct across all four translations, and those classified correctly when centered but lost on at least one shift. Unlike pooled shifted accuracy, each original contributes only once to these counts.

Use `by-digit` to break those counts out by true class so you can see whether augmentation effects are concentrated in particular digits. Each class includes its own denominator.

Use `compare` to count which originals changed from wrong to right or right to wrong after augmentation, separately for centered inputs and the all-four-shifts check.

`confusion` prints true-digit rows and predicted-digit columns for the centered image and each translation, using a stable 0–9 axis for both models and splits.

`paired-intervals` reports augmented-minus-baseline changes for centered accuracy,
mean accuracy over the four translations, and the proportion of originals that
pass all four translations. These are differences in proportions: e.g. 0.10 is
10 percentage points. The 95% percentile intervals use 2,000 paired resamples of
original images within each true digit (seed 42). A resample keeps both models'
predictions and all views of an image together. Intervals describe sampling
uncertainty for these fixed fitted models, not training-seed variation or
performance on other datasets.
