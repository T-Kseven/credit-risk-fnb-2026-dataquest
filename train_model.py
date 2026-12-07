"""Train, validate, and export the leakage-safe credit-risk model."""

import joblib
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from pipeline import build_credit_model, deduplicate_applicants


def train_and_export():
    print("Loading raw training credit data...")
    data = pd.read_csv("train.csv")
    target_column = "default_flag"

    if target_column not in data.columns:
        raise ValueError(f"Training data must include '{target_column}'.")

    data = data.dropna(subset=[target_column])
    data = deduplicate_applicants(data, target_column)
    y = data[target_column].astype(int)
    if not y.isin([0, 1]).all():
        raise ValueError(f"'{target_column}' must contain only 0 and 1.")
    X = data.drop(columns=[target_column])

    X_train, X_valid, y_train, y_valid = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    print("Fitting preprocessing and logistic regression on training split...")
    validation_model = build_credit_model()
    validation_model.fit(X_train, y_train)
    valid_probabilities = validation_model.predict_proba(X_valid)[:, 1]
    validation_auc = roc_auc_score(y_valid, valid_probabilities)
    print(f"Holdout validation AUC: {validation_auc:.4f}")

    print("Refitting the complete scikit-learn pipeline on all training rows...")
    model = build_credit_model()
    model.fit(X, y)

    joblib.dump(model, "model.pkl")
    print("Saved fitted model pipeline to model.pkl.")

    feature_names = model.named_steps["preprocessor"].get_feature_names_out()
    coefficients = pd.DataFrame(
        {
            "Feature": ["intercept", *feature_names],
            "Coefficient": [
                float(model.named_steps["classifier"].intercept_[0]),
                *model.named_steps["classifier"].coef_[0].tolist(),
            ],
        }
    )
    coefficients.to_csv("final_model_coefficients.csv", index=False)
    print("Saved fitted logistic-regression coefficients.")

    try:
        test_data = pd.read_csv("test.csv").dropna(subset=[target_column])
    except FileNotFoundError:
        print("No test.csv found; external test evaluation skipped.")
    else:
        test_data = deduplicate_applicants(test_data, target_column)
        y_test = test_data[target_column].astype(int)
        if not y_test.isin([0, 1]).all():
            raise ValueError(f"'{target_column}' must contain only 0 and 1.")
        test_probabilities = model.predict_proba(
            test_data.drop(columns=[target_column])
        )[:, 1]
        print(
            "Deduplicated external test AUC: "
            f"{roc_auc_score(y_test, test_probabilities):.4f} "
            f"(n={len(test_data):,})"
        )

if __name__ == "__main__":
    train_and_export()
