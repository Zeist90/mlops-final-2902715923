import json
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split


def load_data():
    df = pd.read_csv("data/ai4i2020.csv")
    rename_map = {
        "Air temperature [K]": "air_temp_k",
        "Process temperature [K]": "process_temp_k",
        "Rotational speed [rpm]": "rotational_speed_rpm",
        "Torque [Nm]": "torque_nm",
        "Tool wear [min]": "tool_wear_min",
    }
    df = df.rename(columns=rename_map)

    feature_cols = [
        "air_temp_k",
        "process_temp_k",
        "rotational_speed_rpm",
        "torque_nm",
        "tool_wear_min",
    ]
    X = df[feature_cols]
    y = df["Machine failure"]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


def train_model(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        random_state=42,
    )
    model.fit(X_train, y_train)
    return model


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_data()
    model = train_model(X_train, y_train)
    preds = model.predict(X_test)

    accuracy = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    print(f"Accuracy: {accuracy:.4f} | F1 Score: {f1:.4f}")

    joblib.dump(model, "model.joblib")
    with open("metrics.json", "w") as f:
        json.dump({"accuracy": round(accuracy, 4), "f1_score": round(f1, 4)}, f, indent=2)
