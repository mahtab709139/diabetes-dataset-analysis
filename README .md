# Real-World Diabetes Dataset Analysis

## Project overview
This project explores the diabetes dataset provided by scikit-learn. It includes data quality checks, duplicate removal, descriptive statistics, exploratory visualizations, feature-target correlation, and a baseline linear regression model.

## Dataset
Loaded with `sklearn.datasets.load_diabetes(as_frame=True)`.
Official documentation: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html

The dataset contains 442 observations, 10 baseline features, and a quantitative target measuring disease progression one year after baseline. Feature values are standardized by the dataset provider.

## Setup
```bash
pip install -r requirements.txt
```

## Run
```bash
python analysis.py
```

Charts are saved in `outputs/`.

## Important note
This is an educational analysis, not a clinical diagnostic tool. Correlation does not imply causation.
