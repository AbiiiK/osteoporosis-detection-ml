# Osteoporosis Screening from Hand X-rays (Deep Learning + Machine Learning)

Classifies hand X-rays as **Normal** or **Low Bone Mineral Density (BMD)** by combining image features with
clinical data (age and sex). It compares a multi-modal CNN against classical machine-learning baselines.

> **Research and learning project only. Not a medical device and not for clinical use.**

## Approach

| Model | Inputs | Details |
|-------|--------|---------|
| **CNN Fusion** | X-ray image + age + sex | EfficientNet-B0 (ImageNet pre-trained) image features concatenated with a small clinical-feature branch; focal loss; weighted sampling for class imbalance; grid search over learning rate, dropout and optimiser |
| **Random Forest** | Hand-crafted image features + age + sex | Grey-level mean/std, 32-bin intensity histogram, Laplacian variance; `GridSearchCV` with balanced class weights |
| **SVM** | Same features as Random Forest | RBF kernel; `GridSearchCV` with balanced class weights |

**Labels:** a T-score is computed from each BMD value using a fixed reference mean of 0.86 and SD of 0.12.
Cases with **T-score < −1.0** are labelled Low BMD. That threshold covers osteopenia as well as osteoporosis,
which clinically starts at T ≤ −2.5.

**Pipeline:** load images and clinical data → resize and augment → train and tune each model → evaluate on the
validation split → analyse errors, confidence and decision thresholds → predict on the unlabelled test split.

## Dataset

The data is derived from the **Osteoarthritis Initiative (OAI)**: hand radiographs with age, sex and BMD.

**The data is not included in this repository and is not redistributed.** OAI data is available to registered
users through the NIH data archive under its data use terms. To reproduce the results, obtain access there and
prepare the files in this layout:

```text
<DATASET_PATH>/
  train_groundtruth_BMD_only.csv    # image, interview_age, Gender, BMD
  val_groundtruth_BMD_only.csv
  test_public_new.csv               # image, interview_age, Gender (no labels)
  OAI_Cha/                          # X-ray images
```

| Split | Images | Normal | Low BMD |
|-------|-------:|-------:|--------:|
| Train | 377 | 365 | 12 |
| Validation | 54 | 51 | 3 |
| Test (unlabelled) | 108 | – | – |

## Results (validation split, recorded run)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Confusion matrix (TN / FP / FN / TP) |
|-------|---------:|----------:|-------:|---:|--------:|:------------------------------------:|
| **CNN Fusion** | 98.1% | 100% | 66.7% | 0.80 | 0.928 | 51 / 0 / 1 / 2 |
| Random Forest | 94.4% | 0% | 0% | 0.00 | 0.399 | 51 / 0 / 3 / 0 |
| SVM | 68.5% | 6.3% | 33.3% | 0.11 | 0.471 | 36 / 15 / 2 / 1 |

Source: `outputs/final_results_table.csv` and the confusion-matrix and ROC plots in `outputs/`.

### How to read these numbers

- **Accuracy is misleading here.** Only 3 of the 54 validation images are Low BMD, so a model that predicts
  "Normal" every time scores 94.4%. That is exactly what the Random Forest does. Recall and ROC-AUC are the
  meaningful metrics.
- **The sample is tiny.** Each Low BMD case changes recall by 33 percentage points. Other training runs of the
  same CNN caught 2 of 3 cases (with one false positive) or only 1 of 3. The error-analysis and threshold cells
  in the notebook show the 1-of-3 run.
- **The results are optimistic.** The validation split was used for hyperparameter tuning, checkpoint selection
  and reporting, and there is no separate labelled test set.
- **Hand-crafted features fail.** Random Forest and SVM perform at or below chance (ROC-AUC under 0.5), so simple
  intensity and texture statistics do not capture the signal. The CNN's learned features do.

## Repository contents

```text
osteoporosis_detection.ipynb   # full pipeline: data loading, models, tuning, evaluation, analysis
requirements.txt
outputs/
  final_results_table.csv      # metrics for the recorded run
  cnn_confusion_matrix_consistent.png
  rf_confusion_matrix.png
  svm_confusion_matrix.png
  roc_comparison.png
  feature_importance.png       # Random Forest feature importances
  best_cnn.pth                 # trained CNN Fusion weights (PyTorch)
  rf_model.pkl, svm_model.pkl  # trained scikit-learn models
```

## How to run

1. Get access to the dataset (see **Dataset**) and arrange the files in the layout shown there.
2. **Google Colab (recommended, GPU):** upload the data to Google Drive as `MyDrive/OAI_BMD`, open the notebook
   in Colab, choose a GPU runtime and run all cells. Outputs are written to `MyDrive/osteoporosis_outputs`.
3. **Locally:** `pip install -r requirements.txt`, place the data in `./data`, then run the notebook.
   Outputs go to `./outputs`.

To use a different location, edit `DATASET_PATH` and `OUTPUT_PATH` in the first cell.

Test-set predictions are written to `outputs/BMD_predicted_labels.csv`. That file is git-ignored because its image
file names contain participant IDs.

## Possible improvements

- Use stratified cross-validation, or a held-out labelled test set, so model selection and reporting are separate
- Collect more Low BMD cases, or add a T ≤ −2.5 osteoporosis class
- Calibrate probabilities and choose a decision threshold that favours recall for screening
- Fix random seeds so runs can be reproduced

## Author

Abinayan Krishnamoorthy
