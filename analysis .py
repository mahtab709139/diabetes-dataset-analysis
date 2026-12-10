"""
Real-World Diabetes Dataset Analysis
Reproduces the cleaning, EDA, charts, and baseline regression in the report.
Install: pip install pandas numpy matplotlib scikit-learn
Run: python analysis.py
"""
import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

os.makedirs("outputs", exist_ok=True)
data = load_diabetes(as_frame=True)
df = data.frame.copy()
print("Shape:", df.shape)
print("Missing values:", int(df.isna().sum().sum()))
print("Duplicate rows:", int(df.duplicated().sum()))

df = df.drop_duplicates()
print("\\nDescriptive statistics:\\n", df.describe().T)
corr = df.corr(numeric_only=True)["target"].drop("target").sort_values(key=abs, ascending=False)
print("\\nFeature correlations with target:\\n", corr)

plt.figure(figsize=(7, 4))
plt.hist(df["target"], bins=25, edgecolor="black")
plt.title("Distribution of One-Year Disease Progression")
plt.xlabel("Target value")
plt.ylabel("Number of patients")
plt.tight_layout()
plt.savefig("outputs/target_distribution.png", dpi=160)
plt.close()

plt.figure(figsize=(7, 4))
corr.sort_values().plot(kind="barh")
plt.title("Feature Correlation with Target")
plt.xlabel("Pearson correlation")
plt.tight_layout()
plt.savefig("outputs/feature_correlations.png", dpi=160)
plt.close()

X = df.drop(columns="target")
y = df["target"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = Pipeline([
    ("scaler", StandardScaler()),
    ("regressor", LinearRegression())
])
model.fit(X_train, y_train)
pred = model.predict(X_test)
mae = mean_absolute_error(y_test, pred)
rmse = mean_squared_error(y_test, pred) ** 0.5
r2 = r2_score(y_test, pred)
print(f"\\nMAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R-squared: {r2:.3f}")

plt.figure(figsize=(6, 5))
plt.scatter(y_test, pred, alpha=0.75)
low = min(y_test.min(), pred.min())
high = max(y_test.max(), pred.max())
plt.plot([low, high], [low, high], linestyle="--")
plt.title("Actual vs Predicted Values")
plt.xlabel("Actual target")
plt.ylabel("Predicted target")
plt.tight_layout()
plt.savefig("outputs/actual_vs_predicted.png", dpi=160)
plt.close()
print("\\nCharts saved in the outputs/ folder.")
