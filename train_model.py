"""Train and save the heart disease classifier.

Expected CSV columns are the standard Heart Failure Prediction dataset columns:
Age, Sex, ChestPainType, RestingBP, Cholesterol, FastingBS, RestingECG,
MaxHR, ExerciseAngina, Oldpeak, ST_Slope, HeartDisease.

Run:
    python train_model.py --data heart.csv
"""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = [
    "Age", "RestingBP", "Cholesterol", "FastingBS", "MaxHR", "Oldpeak",
    "Sex_M", "ChestPainType_ASY", "ChestPainType_ATA", "ChestPainType_NAP",
    "ChestPainType_TA", "RestingECG_LVH", "RestingECG_Normal", "RestingECG_ST",
    "ExerciseAngina_Y", "ST_Slope_Down", "ST_Slope_Flat", "ST_Slope_Up",
]


def prepare_data(data: pd.DataFrame):
    required = {
        "Age", "Sex", "ChestPainType", "RestingBP", "Cholesterol", "FastingBS",
        "RestingECG", "MaxHR", "ExerciseAngina", "Oldpeak", "ST_Slope", "HeartDisease",
    }
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    numeric = ["Age", "RestingBP", "Cholesterol", "FastingBS", "MaxHR", "Oldpeak", "HeartDisease"]
    for column in numeric:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=numeric).copy()

    encoded = pd.DataFrame(index=data.index)
    encoded["Age"] = data["Age"]
    encoded["RestingBP"] = data["RestingBP"]
    encoded["Cholesterol"] = data["Cholesterol"]
    encoded["FastingBS"] = data["FastingBS"]
    encoded["MaxHR"] = data["MaxHR"]
    encoded["Oldpeak"] = data["Oldpeak"]
    encoded["Sex_M"] = (data["Sex"].astype(str).str.upper() == "M").astype(int)

    for value in ["ASY", "ATA", "NAP", "TA"]:
        encoded[f"ChestPainType_{value}"] = (data["ChestPainType"] == value).astype(int)
    for value in ["LVH", "Normal", "ST"]:
        encoded[f"RestingECG_{value}"] = (data["RestingECG"] == value).astype(int)
    encoded["ExerciseAngina_Y"] = (data["ExerciseAngina"].astype(str).str.upper() == "Y").astype(int)
    for value in ["Down", "Flat", "Up"]:
        encoded[f"ST_Slope_{value}"] = (data["ST_Slope"] == value).astype(int)

    return encoded[FEATURE_COLUMNS], data["HeartDisease"].astype(int)


def main():
    parser = ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to the training CSV")
    args = parser.parse_args()

    data = pd.read_csv(args.data)
    X, y = prepare_data(data)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=FEATURE_COLUMNS, index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=FEATURE_COLUMNS, index=X_test.index)
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_scaled, y_train)

    predictions = model.predict(X_test_scaled)
    print(f"Accuracy: {accuracy_score(y_test, predictions):.3f}")
    print(f"ROC-AUC:  {roc_auc_score(y_test, model.predict_proba(X_test_scaled)[:, 1]):.3f}")
    print(classification_report(y_test, predictions))

    output_dir = Path(__file__).resolve().parent
    joblib.dump(model, output_dir / "model.pkl")
    joblib.dump(scaler, output_dir / "scaler.pkl")
    joblib.dump(FEATURE_COLUMNS, output_dir / "columns.pkl")
    print(f"Saved model artifacts to {output_dir}")


if __name__ == "__main__":
    main()
