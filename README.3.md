# Features and Tuning

## Overview
This notebook improves a Logistic Regression classifier on the Wisconsin Breast Cancer dataset using engineered features and hyperparameter search.

## What is included
- Four engineered ratio features.
- Stratified 5-fold outer cross-validation for evaluation.
- Inner 4-fold grid search for hyperparameter tuning.
- Identical outer folds for baseline and improved workflows.
- Before-and-after comparison for accuracy, precision, recall, F1-score, and ROC-AUC, including fold-to-fold standard deviations.
- Malignant-class recall is the primary metric.

## Models
- Baseline: standardized Logistic Regression on original features (`C=1`).
- Improved: feature engineering + scaling + Logistic Regression, with `C` and `class_weight` selected by grid search.

## Run locally
Requirements: Python 3.9+, Jupyter, scikit-learn, pandas, numpy, matplotlib.

```bash
pip install jupyter scikit-learn pandas numpy matplotlib
jupyter notebook
```

Open `features_and_tuning.ipynb` and select **Kernel → Restart & Run All**. The dataset is bundled with scikit-learn; no separate download is required.

## Method notes
The nested CV design uses the same outer folds for both approaches. Hyperparameter selection occurs only inside each outer training fold, preventing the outer validation fold from influencing tuning. The notebook also fits a final tuned model on all rows after evaluation; this final fit is for model configuration, not for estimating performance.

This is an educational exercise, not a clinical diagnostic tool. Report the actual notebook results and discuss trade-offs rather than assuming every metric improves.
