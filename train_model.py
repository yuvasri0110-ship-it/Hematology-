from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "cbc_educational_synthetic_dataset.csv"
MODEL_PATH = BASE_DIR / "cbc_model.joblib"

FEATURES = [
    "Age_years", "Sex", "Hemoglobin_g_dL", "RBC_million_uL",
    "WBC_thousand_uL", "Platelets_thousand_uL", "MCV_fL",
    "MCH_pg", "MCHC_g_dL", "Neutrophils_percent", "Lymphocytes_percent"
]
TARGET = "Target_Class"

def train_and_save():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Dataset not found. Put cbc_educational_synthetic_dataset.csv in the same folder as train_model.py."
        )

    df = pd.read_csv(DATA_PATH)
    X = df[FEATURES]
    y = df[TARGET]

    numeric_features = [c for c in FEATURES if c != "Sex"]
    categorical_features = ["Sex"]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocess = ColumnTransformer([
        ("numeric", numeric_pipe, numeric_features),
        ("categorical", categorical_pipe, categorical_features)
    ])

    model = Pipeline([
        ("preprocess", preprocess),
        ("classifier", RandomForestClassifier(
            n_estimators=250, random_state=42, class_weight="balanced"
        ))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("Hold-out accuracy:", round(accuracy_score(y_test, predictions), 3))
    print(classification_report(y_test, predictions, zero_division=0))

    # Refit on all educational records for the demonstration app.
    model.fit(X, y)
    joblib.dump(model, MODEL_PATH)
    print(f"Saved model to: {MODEL_PATH}")

if __name__ == "__main__":
    train_and_save()
