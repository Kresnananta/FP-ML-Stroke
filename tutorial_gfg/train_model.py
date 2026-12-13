"""Reproduksi pelatihan model tutorial GeeksforGeeks (Adult Income Decision Tree).

Menghasilkan `model.pkl` di folder ini dengan urutan 12 fitur persis seperti
dataset Adult setelah membuang `fnlwgt` dan `educational-num`:
1. age, 2. workclass, 3. education, 4. marital-status, 5. occupation,
6. relationship, 7. race, 8. gender, 9. capital-gain, 10. capital-loss,
11. hours-per-week, 12. native-country -> target: income (0: <=50K, 1: >50K).
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import preprocessing
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"

FEATURE_COLUMNS = [
    "age",
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "gender",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "native-country",
]


def train_from_csv(csv_path: Path) -> tuple[DecisionTreeClassifier, float]:
    """Train using a real adult.csv file following the GeeksforGeeks tutorial."""
    df = pd.read_csv(csv_path)
    df.replace("?", np.nan, inplace=True)
    df.fillna(df.mode().iloc[0], inplace=True)

    df.replace(
        [
            "Divorced",
            "Married-AF-spouse",
            "Married-civ-spouse",
            "Married-spouse-absent",
            "Never-married",
            "Separated",
            "Widowed",
        ],
        [
            "divorced",
            "married",
            "married",
            "married",
            "not married",
            "not married",
            "not married",
        ],
        inplace=True,
    )

    category_col = [
        "workclass",
        "race",
        "education",
        "marital-status",
        "occupation",
        "relationship",
        "gender",
        "native-country",
        "income",
    ]
    label_encoder = preprocessing.LabelEncoder()
    for col in category_col:
        df[col] = label_encoder.fit_transform(df[col])

    df.drop(["fnlwgt", "educational-num"], axis=1, inplace=True)

    X = df[FEATURE_COLUMNS].values
    y = df["income"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=100
    )
    dt_clf_gini = DecisionTreeClassifier(
        criterion="gini", random_state=100, max_depth=5, min_samples_leaf=5
    )
    dt_clf_gini.fit(X_train, y_train)
    acc = float(accuracy_score(y_test, dt_clf_gini.predict(X_test)))
    return dt_clf_gini, acc


def train_synthetic_adult_schema() -> tuple[DecisionTreeClassifier, float]:
    """Train on deterministic synthetic data matching the exact encoded Adult schema."""
    rng = np.random.default_rng(100)
    n_rows = 1000

    age = rng.integers(17, 91, size=n_rows)
    workclass = rng.integers(0, 8, size=n_rows)
    education = rng.integers(0, 16, size=n_rows)
    marital_status = rng.integers(0, 3, size=n_rows)
    occupation = rng.integers(0, 14, size=n_rows)
    relationship = rng.integers(0, 6, size=n_rows)
    race = rng.integers(0, 5, size=n_rows)
    gender = rng.integers(0, 2, size=n_rows)
    capital_gain = np.where(rng.random(n_rows) < 0.15, rng.integers(1000, 30000, size=n_rows), 0)
    capital_loss = np.where(rng.random(n_rows) < 0.08, rng.integers(500, 3000, size=n_rows), 0)
    hours_per_week = rng.integers(15, 75, size=n_rows)
    native_country = rng.integers(0, 41, size=n_rows)

    score = (
        0.03 * (age - 35)
        + 0.12 * (education >= 9)
        + 0.8 * (marital_status == 1)
        + 0.04 * (hours_per_week - 40)
        + 1.5 * (capital_gain > 5000)
        + rng.normal(0, 0.5, size=n_rows)
    )
    income = (score > 0.7).astype(int)

    X = np.column_stack(
        [
            age,
            workclass,
            education,
            marital_status,
            occupation,
            relationship,
            race,
            gender,
            capital_gain,
            capital_loss,
            hours_per_week,
            native_country,
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, income, test_size=0.3, random_state=100
    )
    dt_clf_gini = DecisionTreeClassifier(
        criterion="gini", random_state=100, max_depth=5, min_samples_leaf=5
    )
    dt_clf_gini.fit(X_train, y_train)
    acc = float(accuracy_score(y_test, dt_clf_gini.predict(X_test)))
    return dt_clf_gini, acc


def main() -> int:
    if len(sys.argv) > 1:
        csv_path = Path(sys.argv[1])
        model, acc = train_from_csv(csv_path)
        print(f"Trained from CSV ({csv_path}) | Accuracy: {acc:.4f}")
    else:
        model, acc = train_synthetic_adult_schema()
        print(f"Trained from synthetic Adult schema (1000 rows) | Accuracy: {acc:.4f}")

    with open(MODEL_PATH, "wb") as model_file:
        pickle.dump(model, model_file)
    print(f"Saved model to {MODEL_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
