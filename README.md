# Student Performance Analytics: Early Warning System

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-XGBoost%20%7C%20Optuna-orange)

An early-warning system that predicts which university students are at risk of failing or withdrawing, using the [Open University Learning Analytics Dataset (OULAD)](https://analyse.kmi.open.ac.uk/open_dataset). Models are trained on the data that would actually be available at **week 4, week 10 and week 25** of a module, so tutors can intervene while there is still time to help.

Built as a group project for the *Fundamentals of Artificial Intelligence and Data Mining* module (WM9QG-15), following CRISP-DM end to end.

## Results

### At-risk classification (Fail or Withdrawn vs. Pass or Distinction)

Test-set performance of the best model at each checkpoint:

| Checkpoint | Best model | ROC-AUC | Accuracy | At-risk recall | At-risk F1 |
|---|---|---:|---:|---:|---:|
| Week 4 | Random Forest | 0.84 | 0.77 | 0.47 | 0.56 |
| Week 10 | Random Forest | 0.90 | 0.82 | 0.60 | 0.67 |
| Week 25 | Random Forest | 0.94 | 0.89 | 0.73 | 0.81 |

Random Forest and XGBoost were the strongest of the six models compared (KNN, Logistic Regression, Decision Tree, Gaussian Naive Bayes, Random Forest, XGBoost). Prediction quality rises steadily as more weeks of engagement data become available. Each student also receives a risk probability and a triage tier (*Safe*, *Monitor* or *High Priority*) for tutors.

### Final score regression

A gradient boosting regressor, tuned with Optuna, predicts the weighted final assessment score (0–100):

| Checkpoint | MAE | RMSE | R² |
|---|---:|---:|---:|
| Week 4 | 8.5 | 12.4 | 0.68 |
| Week 10 | 6.0 | 10.0 | 0.79 |
| Week 25 | 3.2 | 5.5 | 0.94 |

![Predicted vs. actual final score at week 25](supervised_regression/week25_model/predicted_vs_actual.png)

## Approach

- **Data preparation:** cleaning and merging the seven OULAD tables (student info, registrations, assessments, VLE interactions), followed by stratified sampling
- **Leakage control:** every feature is time-masked to the checkpoint (day 30, 70 or 175), and outcome-derived columns are removed before training
- **Feature engineering:** VLE click activity and trends, assessment statistics, submission behaviour, engagement ratios and registration timing
- **Classification:** SMOTE inside the pipeline for class imbalance, RFE for interpretable feature selection, and stratified cross-validated grid search
- **Regression:** Linear, Random Forest and Gradient Boosting regressors with Optuna tuning, permutation feature importance and residual analysis
- **Clustering:** K-Means, DBSCAN and hierarchical clustering to profile groups of students by engagement

The full methodology and evaluation write-up is in [`final_report.md`](final_report.md) and [`docs/methodology.md`](docs/methodology.md). The presentation slides are in [`docs/presentation.pdf`](docs/presentation.pdf).

## Getting started

```bash
git clone https://github.com/adithinrajesh/Student-performance-analytics-system.git
cd Student-performance-analytics-system
```

```bash
pip install -r requirements.txt
```

Rebuild the time-masked master datasets (already included in `master_datasets/`):

```bash
python feature_engineering_pipeline.py
```

Train and evaluate the classifiers:

```bash
python final_training_data/classification_model.py
```

Train the regression models:

```bash
python supervised_regression/regression_code.py
```

## Repository structure

```text
data/                         Raw and preprocessed OULAD tables
data_preparation/             Cleaning scripts and notebooks for each table
feature_engineering_pipeline.py  Builds time-masked datasets for each checkpoint
master_datasets/              Model-ready datasets (week 4, 10, 25 and clustering)
final_training_data/          Classification pipeline
results/                      Per-student risk reports for each model and week
supervised_regression/        Regression pipeline, saved models and diagnostic plots
clustering/                   K-Means, DBSCAN and hierarchical clustering notebooks
docs/                         Methodology notes and presentation slides
final_report.md               Project report
```

## Team

Group 4: Adithi Rajesh, Saad Zain, Ibrar Ahmed, Umur Ata Ugurer, Gawin Lohaburananont, Anojan Sabaratnam and Sadeesha Ranasinghe.

The original group repository is [sadeekgr/Group-Assignment-FAIDM](https://github.com/sadeekgr/Group-Assignment-FAIDM).

## Tech stack

Python · pandas · scikit-learn · imbalanced-learn (SMOTE) · XGBoost · Optuna · Matplotlib · Seaborn · Jupyter
