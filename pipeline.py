"""Leakage-safe scikit-learn preprocessing and credit-model construction."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.base import BaseEstimator, TransformerMixin


class CreditFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create target-independent credit features without learning from labels."""

    outlier_limits = {
        "age": (18, 100),
        "employment_length_years": (0, 50),
        "num_open_accounts": (0, 30),
        "num_delinquencies_2yr": (0, 15),
        "num_hard_inquiries_6mo": (0, 10),
        "pct_accounts_current": (0, 100),
        "months_at_current_address": (0, None),
        "months_since_oldest_account": (0, None),
    }

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("CreditFeatureEngineer expects a pandas DataFrame.")

        data = X.copy()
        data = data.drop(
            columns=[
                "default_flag",
                "set",
                "applicant_id_hash",
                "branch_code_id",
            ],
            errors="ignore",
        )

        for column, (lower, upper) in self.outlier_limits.items():
            if column in data.columns:
                data[column] = pd.to_numeric(data[column], errors="coerce").clip(
                    lower=lower,
                    upper=upper,
                )

        if "months_since_last_delinquency" in data.columns:
            recency = pd.to_numeric(
                data["months_since_last_delinquency"],
                errors="coerce",
            )
            recency = recency.where(recency >= 0)
            data["delinquency_recency_log"] = np.log1p(recency)
            data = data.drop(columns=["months_since_last_delinquency"])

        # The supplied weekday labels agree with unambiguous ISO dates only
        # about one time in seven, so neither date field is a reliable signal.
        data = data.drop(
            columns=["application_date", "application_dow"],
            errors="ignore",
        )

        if {"loan_amount", "annual_income"}.issubset(data.columns):
            annual_income = pd.to_numeric(data["annual_income"], errors="coerce")
            data["loan_to_annual_income"] = (
                pd.to_numeric(data["loan_amount"], errors="coerce")
                .div(annual_income.where(annual_income > 0))
            )

        if {"dti_ratio", "credit_utilisation_pct"}.issubset(data.columns):
            data["debt_stress_score"] = (
                pd.to_numeric(data["dti_ratio"], errors="coerce")
                * pd.to_numeric(data["credit_utilisation_pct"], errors="coerce").div(100)
            )

        for column in ("annual_income", "loan_amount", "total_revolving_balance"):
            if column in data.columns:
                values = pd.to_numeric(data[column], errors="coerce")
                data[f"log_{column}"] = np.log1p(values.where(values >= 0))
                data = data.drop(columns=[column])

        replacements = {
            "home_ownership": {"renting": "rent", "owner": "own"},
            "loan_purpose": {
                "debt consolidation": "debt_consolidation",
                "home improvement": "home_improvement",
                "major purchase": "major_purchase",
                "small business": "small_business",
            },
        }
        for column in ("home_ownership", "region", "loan_purpose", "email_domain_type"):
            if column in data.columns:
                values = (
                    data[column]
                    .astype("string")
                    .str.lower()
                    .str.strip()
                    .replace({"": pd.NA, "nan": pd.NA, "none": pd.NA})
                )
                if column in replacements:
                    values = values.replace(replacements[column])
                data[column] = values.astype(object)

        for column in data.select_dtypes(include=["bool"]).columns:
            data[column] = data[column].astype("int8")

        data = data.replace([np.inf, -np.inf], np.nan)
        return data


def deduplicate_applicants(
    data: pd.DataFrame,
    target_column: str = "default_flag",
) -> pd.DataFrame:
    """Keep one row per applicant and reject conflicting observed labels."""
    if "applicant_id_hash" not in data.columns:
        return data.copy()

    if target_column in data.columns:
        conflicting_labels = (
            data.loc[data["applicant_id_hash"].notna()]
            .groupby("applicant_id_hash")[target_column]
            .nunique(dropna=True)
            .gt(1)
        )
        if conflicting_labels.any():
            raise ValueError(
                "Applicant IDs have conflicting target labels; "
                "resolve them before deduplication."
            )

    keep_rows = (
        data["applicant_id_hash"].isna()
        | ~data["applicant_id_hash"].duplicated(keep="first")
    )
    return data.loc[keep_rows].copy()


def build_credit_model() -> Pipeline:
    """Build a model that learns imputers and encoders only during fit()."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="constant", fill_value="__missing__"),
            ),
            (
                "onehot",
                OneHotEncoder(drop="first", handle_unknown="ignore"),
            ),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                make_column_selector(dtype_include=np.number),
            ),
            (
                "categorical",
                categorical_pipeline,
                make_column_selector(dtype_exclude=np.number),
            ),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("feature_engineering", CreditFeatureEngineer()),
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(max_iter=5000, random_state=42),
            ),
        ]
    )
