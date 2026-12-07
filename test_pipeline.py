import numpy as np
import pandas as pd
import pytest

from eda_utils import (
    calculate_woe_iv,
    iso_weekday_agreement,
    summarize_applicant_data_quality,
)
from pipeline import (
    CreditFeatureEngineer,
    build_credit_model,
    deduplicate_applicants,
)


def test_feature_engineering_keeps_missing_recency_unknown():
    applicants = pd.DataFrame(
        {
            "applicant_id_hash": ["a", "b"],
            "default_flag": [0, 1],
            "set": ["train", "train"],
            "branch_code_id": [101, 102],
            "months_since_last_delinquency": [np.nan, 12.0],
            "annual_income": [60000.0, 30000.0],
            "loan_amount": [12000.0, 15000.0],
            "total_revolving_balance": [2000.0, 4000.0],
        }
    )

    transformed = CreditFeatureEngineer().fit_transform(
        applicants,
        y=[0, 1],
    )

    assert pd.isna(transformed.loc[0, "delinquency_recency_log"])
    assert transformed.loc[1, "delinquency_recency_log"] == pytest.approx(
        np.log1p(12)
    )
    assert "never_delinquent" not in transformed.columns
    assert "default_flag" not in transformed.columns
    assert "applicant_id_hash" not in transformed.columns
    assert "application_date" not in transformed.columns
    assert "application_dow" not in transformed.columns
    assert transformed.loc[0, "loan_to_annual_income"] == pytest.approx(0.2)
    assert "annual_income" not in transformed.columns
    assert "loan_amount" not in transformed.columns


def test_applicant_quality_reports_repeats_variation_and_label_conflicts():
    applicants = pd.DataFrame(
        {
            "applicant_id_hash": ["a", "a", "b", "c", "c"],
            "default_flag": [0, 0, 1, 0, 1],
            "loan_amount": [1000, 1000, 2000, 3000, 3500],
        }
    )

    summary = summarize_applicant_data_quality(applicants)

    assert summary["source_rows"] == 5
    assert summary["unique_applicants"] == 3
    assert summary["exact_duplicate_rows"] == 1
    assert summary["repeated_applicant_rows"] == 2
    assert summary["repeated_applicant_groups"] == 2
    assert summary["varying_loan_amount_groups"] == 1
    assert summary["conflicting_target_groups"] == 1


def test_iso_weekday_agreement_ignores_ambiguous_date_formats():
    applicants = pd.DataFrame(
        {
            "application_date": [
                "2021-08-28",
                "2021-08-28",
                "08/28/2021",
                "not-a-date",
            ],
            "application_dow": ["Saturday", "Friday", "Saturday", "Monday"],
        }
    )

    assert iso_weekday_agreement(applicants) == (1, 2)


def test_model_pipeline_scores_missing_values_and_unseen_categories():
    applicants = pd.DataFrame(
        {
            "home_ownership": [
                "rent",
                "own",
                "mortgage",
                "rent",
                "own",
                "mortgage",
            ],
            "annual_income": [30000, 45000, np.nan, 60000, 35000, 70000],
            "loan_amount": [9000, 12000, 15000, 8000, 10000, 16000],
        }
    )
    labels = np.array([0, 1, 1, 0, 0, 1])
    model = build_credit_model().fit(applicants, labels)

    with pytest.warns(UserWarning, match="unknown categories"):
        scores = model.predict_proba(
            pd.DataFrame(
                {
                    "home_ownership": ["unseen"],
                    "annual_income": [np.nan],
                    "loan_amount": [11000],
                }
            )
        )

    assert scores.shape == (1, 2)
    assert np.isfinite(scores).all()


def test_deduplicate_applicants_rejects_conflicting_labels():
    applicants = pd.DataFrame(
        {
            "applicant_id_hash": ["a", "a"],
            "default_flag": [0, 1],
        }
    )

    with pytest.raises(ValueError, match="conflicting target labels"):
        deduplicate_applicants(applicants)


def test_deduplicate_applicants_keeps_one_consistent_record():
    applicants = pd.DataFrame(
        {
            "applicant_id_hash": ["a", "a", "b", None, None],
            "default_flag": [0, 0, 1, 1, 0],
            "value": [1, 2, 3, 4, 5],
        }
    )

    deduplicated = deduplicate_applicants(applicants)

    assert deduplicated["applicant_id_hash"].iloc[:2].tolist() == ["a", "b"]
    assert deduplicated["applicant_id_hash"].isna().sum() == 2


def test_woe_iv_is_smoothed_and_sums_across_groups():
    applicants = pd.DataFrame(
        {
            "feature": ["low", "low", "high", "high", None, None],
            "default_flag": [0, 0, 1, 1, 0, 1],
        }
    )

    summary, information_value = calculate_woe_iv(applicants, "feature")

    assert np.isfinite(summary["WoE (non-default / default)"]).all()
    assert information_value == pytest.approx(
        summary["IV contribution"].sum()
    )
    assert "(Missing)" in summary["Feature group"].tolist()