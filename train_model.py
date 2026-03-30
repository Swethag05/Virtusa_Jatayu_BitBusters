"""
FTTP Cost Estimation ML Model Training
Random Forest Regressor for total_cost prediction
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings("ignore")

FEATURES = [
    "premises_count", "fibre_length_km", "road_type", "trenching_type",
    "duct_available", "region"
]
TARGET = "total_cost"
CATEGORICAL = ["road_type", "trenching_type", "region"]
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def load_or_generate_data() -> pd.DataFrame:
    csv_path = os.path.join(os.path.dirname(__file__), "fttp_cost_dataset.csv")
    if not os.path.exists(csv_path):
        from generate_dataset import generate_dataset
        df = generate_dataset(2000)
        df.to_csv(csv_path, index=False)
        print(f"Generated dataset at {csv_path}")
    else:
        df = pd.read_csv(csv_path)
        print(f"Loaded dataset: {len(df)} records from {csv_path}")
    return df


def preprocess(df: pd.DataFrame):
    df = df.copy()
    df["duct_available"] = df["duct_available"].astype(int)
    encoders = {}
    for col in CATEGORICAL:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
    X = df[FEATURES]
    y = df[TARGET]
    return X, y, encoders


def train_model(df: pd.DataFrame):
    print("\n=== FTTP Cost Estimation Model Training ===")

    X, y, encoders = preprocess(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

    print(f"\n--- Model Performance ---")
    print(f"MAE:  £{mae:,.0f}")
    print(f"RMSE: £{rmse:,.0f}")
    print(f"R²:   {r2:.4f}")
    print(f"MAPE: {mape:.2f}%")

    cv_scores = cross_val_score(model, X, y, cv=5, scoring="r2")
    print(f"CV R² (5-fold): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    feature_importances = dict(zip(FEATURES, model.feature_importances_))
    sorted_fi = dict(sorted(feature_importances.items(), key=lambda x: x[1], reverse=True))
    print(f"\n--- Feature Importances ---")
    for feat, imp in sorted_fi.items():
        print(f"  {feat}: {imp:.4f}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, "fttp_cost_model.pkl")
    encoders_path = os.path.join(MODEL_DIR, "label_encoders.pkl")
    meta_path = os.path.join(MODEL_DIR, "model_metadata.json")

    joblib.dump(model, model_path)
    joblib.dump(encoders, encoders_path)

    metadata = {
        "model_type": "RandomForestRegressor",
        "features": FEATURES,
        "target": TARGET,
        "categorical_features": CATEGORICAL,
        "performance": {
            "mae": round(mae, 2),
            "rmse": round(rmse, 2),
            "r2": round(r2, 4),
            "mape": round(mape, 2),
            "cv_r2_mean": round(cv_scores.mean(), 4),
            "cv_r2_std": round(cv_scores.std(), 4),
        },
        "feature_importances": {k: round(v, 4) for k, v in sorted_fi.items()},
        "n_estimators": 200,
        "training_samples": len(X_train),
        "test_samples": len(X_test),
    }
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nModel saved to: {model_path}")
    print(f"Encoders saved to: {encoders_path}")
    print(f"Metadata saved to: {meta_path}")
    return model, encoders, metadata


def load_model():
    model_path = os.path.join(MODEL_DIR, "fttp_cost_model.pkl")
    encoders_path = os.path.join(MODEL_DIR, "label_encoders.pkl")
    meta_path = os.path.join(MODEL_DIR, "model_metadata.json")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Run training first.")

    model = joblib.load(model_path)
    encoders = joblib.load(encoders_path)
    with open(meta_path) as f:
        metadata = json.load(f)
    return model, encoders, metadata


def predict_cost(input_data: dict, model=None, encoders=None) -> dict:
    if model is None or encoders is None:
        model, encoders, _ = load_model()

    row = {
        "premises_count": input_data["premises_count"],
        "fibre_length_km": input_data["fibre_length_km"],
        "road_type": input_data["road_type"],
        "trenching_type": input_data["trenching_type"],
        "duct_available": int(input_data["duct_available"]),
        "region": input_data.get("region", "Urban"),
    }

    for col in CATEGORICAL:
        le = encoders[col]
        val = str(row[col])
        if val not in le.classes_:
            val = le.classes_[0]
        row[col] = le.transform([val])[0]

    X = pd.DataFrame([row])[FEATURES]
    predicted = float(model.predict(X)[0])

    # Get per-tree variance for confidence interval
    tree_preds = np.array([tree.predict(X)[0] for tree in model.estimators_])
    ci_low = float(np.percentile(tree_preds, 5))
    ci_high = float(np.percentile(tree_preds, 95))

    return {
        "predicted_total_cost": round(predicted, 2),
        "confidence_low": round(ci_low, 2),
        "confidence_high": round(ci_high, 2),
        "cost_per_premise": round(predicted / max(input_data["premises_count"], 1), 2),
        "cost_per_km": round(predicted / max(input_data["fibre_length_km"], 0.01), 2),
    }


if __name__ == "__main__":
    df = load_or_generate_data()
    model, encoders, metadata = train_model(df)

    # Quick smoke test
    test_input = {
        "premises_count": 200,
        "fibre_length_km": 1.5,
        "road_type": "Residential",
        "trenching_type": "Open-Cut",
        "duct_available": False,
        "region": "Urban-Core",
    }
    result = predict_cost(test_input, model, encoders)
    print(f"\n--- Smoke Test ---")
    print(f"Input: {test_input}")
    print(f"Predicted Total Cost: £{result['predicted_total_cost']:,.0f}")
    print(f"90% CI: £{result['confidence_low']:,.0f} – £{result['confidence_high']:,.0f}")
    print(f"Cost per Premise: £{result['cost_per_premise']:,.0f}")
    print(f"Cost per km: £{result['cost_per_km']:,.0f}")