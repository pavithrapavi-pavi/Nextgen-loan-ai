import os
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score, f1_score

def train():
    dataset_path = "loan_approval_dataset.csv"
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found at {dataset_path}")

    print(f"Loading dataset from {dataset_path}...")
    df = pd.read_csv(dataset_path)
    df.columns = df.columns.str.strip()

    # Normalize target
    df["loan_status"] = df["loan_status"].astype(str).str.strip().map({"Approved": 1, "Rejected": 0})

    feature_cols = [
        "no_of_dependents",
        "education",
        "self_employed",
        "income_annum",
        "loan_amount",
        "loan_term",
        "cibil_score",
        "residential_assets_value",
        "commercial_assets_value",
        "luxury_assets_value",
        "bank_asset_value"
    ]

    X = df[feature_cols].copy()
    y = df["loan_status"]

    # Preprocessing
    X["education"] = X["education"].astype(str).str.strip().map({"Graduate": 1, "Not Graduate": 0}).fillna(0)
    X["self_employed"] = X["self_employed"].astype(str).str.strip().map({"Yes": 1, "No": 0}).fillna(0)
    X = X.fillna(0)

    # Train test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Training Random Forest Classifier on {len(X_train)} samples...")
    rf_model = RandomForestClassifier(
        n_estimators=150,
        max_depth=12,
        min_samples_split=4,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    rf_model.fit(X_train, y_train)

    y_pred = rf_model.predict(X_test)
    y_prob = rf_model.predict_proba(X_test)[:, 1]

    acc = float(accuracy_score(y_test, y_pred))
    auc = float(roc_auc_score(y_test, y_prob))
    f1 = float(f1_score(y_test, y_pred))

    print(f"Model Results: Accuracy = {acc:.4f}, ROC-AUC = {auc:.4f}, F1-Score = {f1:.4f}")

    # Feature importance
    feature_importances = dict(zip(feature_cols, [float(v) for v in rf_model.feature_importances_]))
    sorted_importances = sorted(feature_importances.items(), key=lambda x: x[1], reverse=True)
    print("Top Feature Importances:")
    for f, imp in sorted_importances:
        print(f"  {f}: {imp:.4f}")

    # Save artifact
    model_payload = {
        "model": rf_model,
        "feature_cols": feature_cols,
        "feature_importances": feature_importances,
        "metrics": {
            "accuracy": acc,
            "roc_auc": auc,
            "f1_score": f1
        },
        "benchmarks": {
            "mean_income": float(df["income_annum"].mean()),
            "mean_loan_amount": float(df["loan_amount"].mean()),
            "mean_cibil": float(df["cibil_score"].mean()),
            "median_cibil": float(df["cibil_score"].median())
        }
    }

    model_file = "loan_rf_model.pkl"
    joblib.dump(model_payload, model_file)
    print(f"Saved trained Random Forest model payload to {model_file} successfully!")

    # Also save metadata json
    meta = {
        "features": feature_cols,
        "feature_importances": feature_importances,
        "metrics": model_payload["metrics"],
        "benchmarks": model_payload["benchmarks"]
    }
    with open("model_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

if __name__ == "__main__":
    train()
