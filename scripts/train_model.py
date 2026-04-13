import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import json

from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve
)

# -----------------------------
# CONFIG
# -----------------------------
DATA_PATH = "data/raw/creditcard.csv"
ARTIFACTS_DIR = "artifacts"
MODEL_NAME = "xgboost"   # change this later

RANDOM_STATE = 42
TEST_SIZE = 0.2

# -----------------------------
# 1. Load Dataset
# -----------------------------
print("Loading dataset...")
df = pd.read_csv(DATA_PATH)

X = df.drop("Class", axis=1)
y = df["Class"]

print(f"Dataset shape: {df.shape}")
print(f"Fraud distribution:\n{y.value_counts(normalize=True)}")

# -----------------------------
# 2. Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

# -----------------------------
# 3. Preprocessing
# Only scale Time and Amount
# -----------------------------
numeric_features_to_scale = ["Time", "Amount"]

preprocessor = ColumnTransformer(
    transformers=[
        ("scale_selected", StandardScaler(), numeric_features_to_scale)
    ],
    remainder="passthrough"
)

# -----------------------------
# 4. Model Factory
# -----------------------------
def get_model(model_name: str):
    if model_name == "logistic_regression":
        return LogisticRegression(
            solver="liblinear",
            penalty="l2",
            C=1.0,
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        )

    elif model_name == "decision_tree":
        return DecisionTreeClassifier(
            max_depth=6,
            min_samples_split=20,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=RANDOM_STATE
        )

    elif model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            min_samples_split=20,
            min_samples_leaf=10,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE
        )
    elif model_name == "xgboost":
        return XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    else:
        raise ValueError(f"Unsupported model: {model_name}")

# -----------------------------
# 5. Build Pipeline
# -----------------------------
model = get_model(MODEL_NAME)

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])

# -----------------------------
# 6. Train Model
# -----------------------------
print(f"Training {MODEL_NAME} model...")
pipeline.fit(X_train, y_train)

# -----------------------------
# 7. Evaluate Model
# -----------------------------
print("Evaluating model...")
y_pred = pipeline.predict(X_test)
y_proba = pipeline.predict_proba(X_test)[:, 1]


# -----------------------------
# 7.5 Save Reference Monitoring Stats
# -----------------------------
reference_stats = {
    "avg_amount": round(X_train["Amount"].mean(), 2),
    "avg_fraud_probability": round(float(y_proba.mean()), 4)
}

reference_stats_path = os.path.join(ARTIFACTS_DIR, "reference_stats.json")
with open(reference_stats_path, "w") as f:
    json.dump(reference_stats, f, indent=4)

print(f"Reference stats saved to: {reference_stats_path}")
print(f"Reference stats: {reference_stats}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

roc_auc = roc_auc_score(y_test, y_proba)
pr_auc = average_precision_score(y_test, y_proba)

print(f"ROC-AUC Score: {roc_auc:.4f}")
print(f"PR-AUC Score: {pr_auc:.4f}")

# -----------------------------
# 8. Threshold Analysis
# -----------------------------
precision, recall, thresholds = precision_recall_curve(y_test, y_proba)

precision, recall, thresholds = precision_recall_curve(y_test, y_proba)

threshold_df = pd.DataFrame({
    "threshold": thresholds,
    "precision": precision[:-1],
    "recall": recall[:-1]
})

print("\nThreshold Analysis (Filtered):")
filtered = threshold_df[
    (threshold_df["threshold"] >= 0.01) &
    (threshold_df["threshold"] <= 0.99)
].copy()

# Show useful threshold checkpoints
checkpoints = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95]

for cp in checkpoints:
    closest = filtered.iloc[(filtered["threshold"] - cp).abs().argsort()[:1]]
    row = closest.iloc[0]
    print(f"Threshold: {row['threshold']:.2f}, Precision: {row['precision']:.2f}, Recall: {row['recall']:.2f}")
# -----------------------------
# 9. Save Model
# -----------------------------
os.makedirs(ARTIFACTS_DIR, exist_ok=True)
model_output_path = os.path.join(ARTIFACTS_DIR, f"{MODEL_NAME}_pipeline.pkl")
joblib.dump(pipeline, model_output_path)

print(f"\nModel saved to: {model_output_path}")