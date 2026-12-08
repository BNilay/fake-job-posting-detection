# Fake Job Posting Detection

A group machine learning project for detecting fraudulent online job advertisements using structured features, text-derived indicators and explainable AI (SHAP). Developed for the Machine Learning course at Sakarya University.

## Overview

The EMSCAD dataset contains 17,880 postings and 18 columns. After removing 281 exact duplicates (excluding job ID), 17,599 postings remain: 16,743 legitimate and 856 fraudulent (4.86%). The target `fraudulent` is binary (0 = legitimate, 1 = fraudulent). Minority-class F1 is the primary metric.

## Methodology

- Exploratory data analysis, missing values and invalid salary handling
- Feature engineering, encoding, scaling and feature selection
- Stratified 80/20 train/test split and five-fold cross-validation
- Class imbalance experiments (class weighting and SMOTE)
- Logistic Regression, Random Forest, KNN and XGBoost; hyperparameter optimization
- Near-duplicate analysis, grouped cross-validation and overfitting diagnostics
- SHAP global and local explanations, error and decision-threshold analysis

## Reported test results

| Model | Precision | Recall | F1 | AP | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random Forest | 0.925 | 0.719 | 0.809 | 0.907 | 0.989 |
| XGBoost | 0.710 | 0.772 | 0.739 | 0.835 | 0.976 |
| KNN | 0.851 | 0.602 | 0.705 | 0.736 | 0.952 |
| Logistic Regression | 0.747 | 0.363 | 0.488 | 0.566 | 0.921 |

Random Forest was selected by training CV F1. Near-duplicate postings inflate conventional scores: grouped CV F1 drops from 0.786 to 0.684, and F1 on previously unseen postings is 0.686. These are distinct evaluations, not interchangeable estimates. SHAP highlights company logo, company profile, country and money-related indicators; these associations are not causal evidence. The dataset is from a single source and is geographically imbalanced. This is an academic experiment, not a production fraud detector.

## Getting started (local)

Download or clone this repository, then open a terminal in its root. A Python virtual environment is recommended.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab
```

Download the CSV following [data instructions](data/README.md). Open `notebooks/fake_job_detection.ipynb`, select the Python environment and run cells in order. Training and cross-validation may take substantial time. The notebook writes models, figures and result tables to generated directories at the project root.

### Google Colab

Upload an extracted copy of the repository (including the downloaded CSV) to Colab under `/content/fake-job-posting-detection`, or clone your repository there if authorized. Open the notebook and run the following in a separate setup cell before running the notebook:

```python
%cd /content/fake-job-posting-detection
%pip install -r requirements.txt
```

No shared Drive mount is required. Colab runtime files are temporary. Save generated outputs separately if needed.

## Repository contents

- [Experiment notebook](notebooks/fake_job_detection.ipynb) — original experimental workflow and saved results
- [Project report (Turkish)](reports/project_report.pdf)
- [Dataset instructions](data/README.md)
- [Dependencies](requirements.txt)

## Contributors

| Contributor | Work package |
| --- | --- |
| Belkıs Nilay Yılmaz | WP1 — data cleaning and EDA |
| Zekiye Nur Kırat | WP2 — preprocessing, feature engineering and imbalance experiments |
| Hüseyin Yığcı | WP3 — model development, tuning and near-duplicate analysis |
| Ümit Çetin | WP3 — overfitting and grouped validation |
| Alpcan Ekşi | WP4 — SHAP, model comparison and error analysis |

## References

- [EMSCAD — Vidros et al. (2017)](https://doi.org/10.3390/fi9010006)
- [SHAP — Lundberg & Lee (2017)](https://arxiv.org/abs/1705.07874)
- [SMOTE — Chawla et al. (2002)](https://doi.org/10.1613/jair.953)

## Reproducibility note

The published notebook retains recorded experiment outputs. Setup paths were adapted for portability, and student IDs removed. The original runtime package versions were not recorded; the dependency list is not a lockfile. Full training has not been rerun after packaging because the source CSV was not included in the submitted archive. Results above are from the original report. No open-source license has been selected; obtain team consent before public release.
