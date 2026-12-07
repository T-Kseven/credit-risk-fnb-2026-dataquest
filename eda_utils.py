"""EDA-only credit-risk summaries; these features are not used by the model."""

import numpy as np
import pandas as pd


def summarize_applicant_data_quality(
    data: pd.DataFrame,
    applicant_column: str = "applicant_id_hash",
    target_column: str = "default_flag",
) -> dict[str, int]:
    """Summarize duplicate applicants, repeated loan amounts, and label conflicts."""
    if applicant_column not in data.columns:
        raise ValueError(f"'{applicant_column}' must be present.")

    identified = data[applicant_column].notna()
    applicant_groups = data.loc[identified].groupby(
        applicant_column,
        sort=False,
    )
    group_sizes = applicant_groups.size()
    repeated_groups = group_sizes.gt(1)
    repeated_rows = identified & data[applicant_column].duplicated(keep="first")

    varying_loan_groups = 0
    if "loan_amount" in data.columns:
        varying_loan_groups = int(
            applicant_groups["loan_amount"]
            .nunique(dropna=False)
            .gt(1)
            .sum()
        )

    conflicting_label_groups = 0
    if target_column in data.columns:
        conflicting_label_groups = int(
            applicant_groups[target_column]
            .nunique(dropna=True)
            .gt(1)
            .sum()
        )

    return {
        "source_rows": int(len(data)),
        "unique_applicants": int(data[applicant_column].nunique(dropna=True)),
        "exact_duplicate_rows": int(data.duplicated().sum()),
        "repeated_applicant_rows": int(repeated_rows.sum()),
        "repeated_applicant_groups": int(repeated_groups.sum()),
        "varying_loan_amount_groups": varying_loan_groups,
        "conflicting_target_groups": conflicting_label_groups,
    }


def iso_weekday_agreement(
    data: pd.DataFrame,
    date_column: str = "application_date",
    weekday_column: str = "application_dow",
) -> tuple[int, int]:
    """Count weekday matches only for unambiguous ISO-formatted date strings."""
    if date_column not in data.columns or weekday_column not in data.columns:
        raise ValueError(
            f"Both '{date_column}' and '{weekday_column}' must be present."
        )

    date_values = data[date_column].astype("string")
    iso_mask = date_values.str.fullmatch(r"\d{4}-\d{2}-\d{2}", na=False)
    iso_values = date_values.loc[iso_mask]
    parsed_dates = pd.to_datetime(
        iso_values,
        format="%Y-%m-%d",
        errors="coerce",
    )
    observed_weekdays = (
        data.loc[parsed_dates.index, weekday_column]
        .astype("string")
        .str.strip()
        .str.casefold()
    )
    valid = parsed_dates.notna() & observed_weekdays.notna()
    matches = (
        parsed_dates.dt.day_name()
        .astype("string")
        .str.casefold()
        .eq(observed_weekdays)
    )
    return int(matches[valid].sum()), int(valid.sum())


def calculate_woe_iv(
    data: pd.DataFrame,
    feature: str,
    target: str = "default_flag",
    bins: int = 10,
) -> tuple[pd.DataFrame, float]:
    """Return smoothed WoE/IV by feature group for a binary target."""
    if feature not in data.columns or target not in data.columns:
        raise ValueError(f"Both '{feature}' and '{target}' must be present.")
    if bins < 1:
        raise ValueError("'bins' must be at least 1.")

    values = data[feature]
    labels = data[target]
    valid_labels = labels.dropna()
    if not valid_labels.isin([0, 1]).all() or valid_labels.nunique() != 2:
        raise ValueError("WoE/IV requires both target classes encoded as 0 and 1.")

    if pd.api.types.is_numeric_dtype(values) and values.nunique(dropna=True) > 1:
        bin_count = min(bins, int(values.nunique(dropna=True)))
        groups = pd.qcut(values, q=bin_count, duplicates="drop").astype("string")
    else:
        groups = values.astype("string")
    groups = groups.fillna("(Missing)")

    counts = pd.crosstab(groups, labels).reindex(columns=[0, 1], fill_value=0)
    if counts.empty:
        raise ValueError("No feature/target observations are available.")

    smoothing = 0.5
    good = counts[0].astype(float) + smoothing
    bad = counts[1].astype(float) + smoothing
    good_share = good / good.sum()
    bad_share = bad / bad.sum()
    woe = np.log(good_share / bad_share)
    contribution = (good_share - bad_share) * woe

    summary = pd.DataFrame(
        {
            "Applicants": counts.sum(axis=1),
            "Non-defaults": counts[0],
            "Defaults": counts[1],
            "Default rate": counts[1] / counts.sum(axis=1),
            "WoE (non-default / default)": woe,
            "IV contribution": contribution,
        }
    )
    summary.index.name = "Feature group"
    summary = summary.reset_index()
    return summary, float(contribution.sum())
