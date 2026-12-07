"""Refresh the report's charts and metrics from the current fitted model."""

from __future__ import annotations

import tempfile
from io import BytesIO
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR
from pptx.util import Inches, Pt
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from eda_utils import iso_weekday_agreement, summarize_applicant_data_quality
from pipeline import deduplicate_applicants


ORIGINAL_REPORT_PATH = Path("DataQuest 2026 Report.pptx")
REPORT_PATH = Path("DataQuest 2026 Report - Improved.pptx")
THRESHOLD = 0.35
OPERATING_THRESHOLDS = (0.15, 0.20, 0.25, 0.35, 0.50)
COLORS = {
    "navy": "10243A",
    "navy_card": "193B55",
    "teal": "18A999",
    "teal_light": "87DAD0",
    "white": "FFFFFF",
    "muted": "64778A",
    "light": "F3F6FA",
    "body": "33495E",
    "coral": "E97855",
}


def _add_textbox(
    slide,
    text: str,
    left: float,
    top: float,
    width: float,
    height: float,
    *,
    size: float,
    color: str,
    bold: bool = False,
) -> None:
    shape = slide.shapes.add_textbox(
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
    )
    frame = shape.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = Inches(0.02)
    frame.margin_right = Inches(0.02)
    frame.margin_top = Inches(0.01)
    frame.margin_bottom = Inches(0.01)
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    paragraph = frame.paragraphs[0]
    paragraph.space_before = Pt(0)
    paragraph.space_after = Pt(0)
    run = paragraph.add_run()
    run.text = text
    run.font.name = "Aptos"
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = RGBColor.from_string(color)


def _add_card(slide, left: float, top: float, width: float, height: float, color: str):
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
    )
    card.fill.solid()
    card.fill.fore_color.rgb = RGBColor.from_string(color)
    card.line.fill.background()
    return card


def _redesign_cover(slide, cover_picture, training_count: int, auc: float) -> None:
    for shape in list(slide.shapes):
        slide.shapes._spTree.remove(shape._element)

    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = RGBColor.from_string(COLORS["navy"])
    accent = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        0,
        0,
        Inches(0.18),
        Inches(7.5),
    )
    accent.fill.solid()
    accent.fill.fore_color.rgb = RGBColor.from_string(COLORS["teal"])
    accent.line.fill.background()

    image_left, image_top = 7.45, 1.08
    image_width, image_height = 5.35, 4.51
    _add_card(
        slide,
        image_left - 0.08,
        image_top - 0.08,
        image_width + 0.16,
        image_height + 0.16,
        COLORS["teal"],
    )
    image = slide.shapes.add_picture(
        BytesIO(cover_picture.image.blob),
        Inches(image_left),
        Inches(image_top),
        width=Inches(image_width),
        height=Inches(image_height),
    )
    image.crop_left = cover_picture.crop_left
    image.crop_right = cover_picture.crop_right
    image.crop_top = cover_picture.crop_top
    image.crop_bottom = cover_picture.crop_bottom

    _add_textbox(
        slide,
        "FNB DATAQUEST 2026  /  ANALYTICS COMPETITION",
        0.82,
        0.72,
        6.15,
        0.36,
        size=10,
        color=COLORS["teal_light"],
        bold=True,
    )
    _add_textbox(
        slide,
        "Interpretable\ncredit risk model",
        0.82,
        1.53,
        6.15,
        1.62,
        size=34,
        color=COLORS["white"],
        bold=True,
    )
    _add_textbox(
        slide,
        "Exploratory analysis and a leakage-safe logistic regression model",
        0.84,
        3.42,
        6.05,
        0.75,
        size=17,
        color="D5E0EA",
    )
    divider = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(0.84),
        Inches(4.62),
        Inches(4.2),
        Inches(0.06),
    )
    divider.fill.solid()
    divider.fill.fore_color.rgb = RGBColor.from_string(COLORS["teal"])
    divider.line.fill.background()
    _add_textbox(
        slide,
        "THEMBA MAVIMBELA  |  SOL PLAATJE UNIVERSITY",
        0.84,
        4.96,
        6.15,
        0.32,
        size=10,
        color="B9C9D7",
        bold=True,
    )
    _add_textbox(
        slide,
        "SIMULATED LOAN-BOOK CASE STUDY",
        0.84,
        5.35,
        6.15,
        0.28,
        size=9,
        color="87DAD0",
        bold=True,
    )

    _add_textbox(
        slide,
        f"{training_count:,}",
        7.56,
        5.83,
        2.45,
        0.40,
        size=20,
        color=COLORS["white"],
        bold=True,
    )
    _add_textbox(
        slide,
        "unique training applicants",
        7.56,
        6.20,
        2.55,
        0.26,
        size=9,
        color="D5E0EA",
    )
    _add_textbox(
        slide,
        f"{auc:.4f}",
        10.36,
        5.83,
        2.30,
        0.40,
        size=20,
        color=COLORS["teal_light"],
        bold=True,
    )
    _add_textbox(
        slide,
        "held-out test AUC",
        10.36,
        6.20,
        2.30,
        0.26,
        size=9,
        color="D5E0EA",
    )
    _add_textbox(
        slide,
        "A risk-ranking study—not an automatic lending decision.",
        0.84,
        6.52,
        6.15,
        0.34,
        size=10,
        color="D5E0EA",
    )


def _add_slide_header(slide, section: str, title: str, page: str) -> None:
    _add_textbox(
        slide,
        section,
        0.68,
        0.38,
        11.7,
        0.27,
        size=9,
        color=COLORS["teal"],
        bold=True,
    )
    _add_textbox(
        slide,
        title,
        0.68,
        0.82,
        12.0,
        0.62,
        size=24,
        color=COLORS["navy"],
        bold=True,
    )
    _add_textbox(
        slide,
        "DATAQUEST 2026  |  CREDIT RISK ANALYSIS",
        0.68,
        7.12,
        8.0,
        0.18,
        size=8,
        color=COLORS["muted"],
    )
    _add_textbox(
        slide,
        page,
        11.65,
        7.10,
        1.0,
        0.20,
        size=8,
        color=COLORS["muted"],
    )


def _add_research_slide(presentation) -> None:
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = RGBColor.from_string(COLORS["light"])
    _add_slide_header(
        slide,
        "08  /  RESEARCH & INTERPRETATION",
        "I chose logistic regression; feature design still matters.",
        "09 / 10",
    )

    card_top, card_height, card_width = 1.72, 4.55, 3.92
    card_lefts = (0.68, 4.72, 8.76)
    for left in card_lefts:
        _add_card(slide, left, card_top, card_width, card_height, COLORS["white"])

    _add_textbox(
        slide,
        "LOGISTIC REGRESSION",
        0.98,
        1.98,
        3.3,
        0.3,
        size=10,
        color=COLORS["teal"],
        bold=True,
    )
    _add_textbox(
        slide,
        "η = β₀ + Σ βⱼ xⱼ\np = 1 / (1 + e⁻η)",
        0.98,
        2.45,
        3.3,
        0.88,
        size=19,
        color=COLORS["navy"],
        bold=True,
    )
    _add_textbox(
        slide,
        "The model adds the engineered inputs in log-odds space. I can inspect its coefficients; more flexible models can find complex patterns but are harder to explain.",
        0.98,
        3.52,
        3.28,
        1.45,
        size=12,
        color=COLORS["body"],
    )

    _add_textbox(
        slide,
        "WEIGHT OF EVIDENCE / IV",
        5.02,
        1.98,
        3.3,
        0.3,
        size=10,
        color=COLORS["teal"],
        bold=True,
    )
    _add_textbox(
        slide,
        "WoE = ln(% non-default / % default)\nIV = Σ (good share − bad share) × WoE",
        5.02,
        2.42,
        3.32,
        1.05,
        size=14,
        color=COLORS["navy"],
        bold=True,
    )
    _add_textbox(
        slide,
        "I use WoE and IV to explore one feature at a time. They are not model encodings or automatic feature-selection rules in this project.",
        5.02,
        3.65,
        3.28,
        1.42,
        size=12,
        color=COLORS["body"],
    )

    _add_textbox(
        slide,
        "READING PERFORMANCE",
        9.06,
        1.98,
        3.3,
        0.3,
        size=10,
        color=COLORS["teal"],
        bold=True,
    )
    _add_textbox(
        slide,
        "AUC / Gini: ranking\nPrecision: quality of flags\nRecall: defaults caught",
        9.06,
        2.44,
        3.32,
        1.18,
        size=14,
        color=COLORS["navy"],
        bold=True,
    )
    _add_textbox(
        slide,
        "AUC and Gini describe ranking across cutoffs. Precision, recall, F1 and accuracy change with the cutoff; accuracy can hide missed defaults.",
        9.06,
        3.82,
        3.28,
        1.36,
        size=12,
        color=COLORS["body"],
    )

    _add_textbox(
        slide,
        "Before any real-world use, I would review age, region, housing and digital-access features for proxy and fairness concerns. Simulated associations do not prove cause or fairness.",
        0.72,
        6.48,
        11.9,
        0.42,
        size=10,
        color=COLORS["body"],
    )


def _add_equation_slide(presentation, coefficient_data: pd.DataFrame) -> None:
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = RGBColor.from_string(COLORS["light"])
    _add_slide_header(
        slide,
        "09  /  FINAL LOGISTIC REGRESSION FORM",
        "The model includes its preprocessing, not just its coefficients.",
        "10 / 10",
    )

    _add_card(slide, 0.68, 1.72, 7.18, 4.80, COLORS["white"])
    _add_card(slide, 8.08, 1.72, 4.58, 4.80, COLORS["white"])

    _add_textbox(
        slide,
        "LINEAR PREDICTOR AND DEFAULT PROBABILITY",
        1.00,
        2.00,
        6.45,
        0.28,
        size=10,
        color=COLORS["teal"],
        bold=True,
    )
    _add_textbox(
        slide,
        "η(x) = β₀ + Σⱼ₌₁ᵖ βⱼ zⱼ(x)\nP(default | x) = 1 / (1 + e⁻η)",
        1.00,
        2.52,
        6.50,
        1.05,
        size=19,
        color=COLORS["navy"],
        bold=True,
    )
    _add_textbox(
        slide,
        "The pipeline builds target-independent ratios and log1p features, fills numeric gaps with training-set medians and missingness indicators, scales numeric inputs, and one-hot encodes categories. I left out the inconsistent date and weekday fields.",
        1.00,
        3.82,
        6.40,
        1.55,
        size=12,
        color=COLORS["body"],
    )

    intercept = coefficient_data.loc[
        coefficient_data["Feature"].eq("intercept"),
        "Coefficient",
    ]
    coefficients = coefficient_data.loc[
        ~coefficient_data["Feature"].eq("intercept")
    ].copy()
    coefficients["abs_coefficient"] = coefficients["Coefficient"].abs()
    largest = coefficients.nlargest(5, "abs_coefficient")
    _add_textbox(
        slide,
        f"β₀ = {float(intercept.iloc[0]):+.4f}  ·  p = {len(coefficients)} fitted columns",
        1.00,
        5.73,
        6.38,
        0.38,
        size=11,
        color=COLORS["navy"],
        bold=True,
    )
    _add_textbox(
        slide,
        "LARGEST ABSOLUTE COEFFICIENTS",
        8.38,
        2.00,
        3.95,
        0.28,
        size=10,
        color=COLORS["teal"],
        bold=True,
    )
    coefficient_lines = [
        f"{str(row.Feature).replace('numeric__', '').replace('categorical__', '')}: "
        f"{row.Coefficient:+.3f}"
        for row in largest.itertuples()
    ]
    _add_textbox(
        slide,
        "\n".join(coefficient_lines),
        8.38,
        2.48,
        3.95,
        2.20,
        size=11,
        color=COLORS["body"],
    )
    _add_textbox(
        slide,
        "I saved all coefficients in final_model_coefficients.csv and the fitted pipeline in model.pkl. Coefficients describe model associations, not causes.",
        8.38,
        4.90,
        3.95,
        1.25,
        size=10,
        color=COLORS["muted"],
    )


def _set_text(shape, value: str) -> None:
    paragraphs = shape.text_frame.paragraphs
    for paragraph in paragraphs:
        for run in paragraph.runs:
            run.text = ""
    first_run = paragraphs[0].runs[0] if paragraphs[0].runs else None
    if first_run is None:
        first_run = paragraphs[0].add_run()
    first_run.text = value
    for paragraph in paragraphs[1:]:
        paragraph.text = ""


def _set_named_text(slide, shape_name: str, value: str) -> None:
    matches = [
        shape
        for shape in slide.shapes
        if shape.name == shape_name and shape.has_text_frame
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one text shape named '{shape_name}'.")
    _set_text(matches[0], value)


def _replace_only_picture(slide, image_path: Path) -> None:
    pictures = [
        shape
        for shape in slide.shapes
        if shape.shape_type == MSO_SHAPE_TYPE.PICTURE
    ]
    if len(pictures) != 1:
        raise ValueError("Expected one chart image on the selected slide.")
    picture = pictures[0]
    left, top, width, height = (
        picture.left,
        picture.top,
        picture.width,
        picture.height,
    )
    slide.shapes._spTree.remove(picture._element)
    slide.shapes.add_picture(
        str(image_path),
        left=left,
        top=top,
        width=width,
        height=height,
    )


def _remove_previous_generated_slides(presentation) -> None:
    if len(presentation.slides) == 8:
        return
    if len(presentation.slides) != 10:
        raise ValueError(
            "Expected the 8-slide report template or its 10-slide generated version."
        )

    expected_labels = (
        "08  /  RESEARCH & INTERPRETATION",
        "09  /  FINAL LOGISTIC REGRESSION FORM",
    )
    for slide, label in zip(list(presentation.slides)[8:], expected_labels):
        if not any(
            shape.has_text_frame and shape.text.strip() == label
            for shape in slide.shapes
        ):
            raise ValueError("Unexpected extra slides in the report template.")

    for slide_id in list(presentation.slides._sldIdLst)[8:]:
        presentation.part.drop_rel(slide_id.rId)
        presentation.slides._sldIdLst.remove(slide_id)


def _operating_metrics(y_true: np.ndarray, probabilities: np.ndarray, cutoff: float):
    predictions = (probabilities >= cutoff).astype(int)
    return {
        "flagged_share": float(predictions.mean()),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
    }


def _make_charts(train_data, y_test, probabilities, auc, destination: Path) -> None:
    matplotlib.use("Agg")
    colors = {"navy": "#16324F", "teal": "#168A8A", "orange": "#E58A2B"}
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titleweight": "bold",
            "axes.edgecolor": "#C7D0D9",
            "axes.labelcolor": colors["navy"],
            "xtick.color": colors["navy"],
            "ytick.color": colors["navy"],
        }
    )

    home_ownership = (
        train_data["home_ownership"]
        .astype("string")
        .str.lower()
        .str.strip()
        .replace({"renting": "rent", "owner": "own"})
    )
    ownership_summary = (
        train_data.assign(home_ownership=home_ownership)
        .groupby("home_ownership", dropna=False)["default_flag"]
        .agg(["mean", "count"])
        .sort_values("mean")
    )
    figure, axis = plt.subplots(figsize=(8, 4.2))
    bars = axis.bar(
        ownership_summary.index.astype(str),
        ownership_summary["mean"] * 100,
        color=colors["teal"],
        width=0.62,
    )
    baseline = train_data["default_flag"].mean() * 100
    axis.axhline(
        baseline,
        color=colors["orange"],
        linestyle="--",
        linewidth=1.6,
        label=f"Portfolio baseline {baseline:.2f}%",
    )
    axis.bar_label(
        bars,
        labels=[
            f"{rate:.1f}%  (n={count:,})"
            for rate, count in zip(
                ownership_summary["mean"] * 100,
                ownership_summary["count"],
            )
        ],
        padding=4,
        fontsize=8,
        color=colors["navy"],
    )
    axis.set_ylabel("Observed default rate")
    axis.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter())
    axis.set_ylim(0, max(19, ownership_summary["mean"].max() * 100 + 3))
    axis.grid(axis="y", alpha=0.2)
    axis.set_axisbelow(True)
    axis.legend(frameon=False, loc="upper left", fontsize=8)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    ownership_chart = destination / "ownership.png"
    figure.savefig(ownership_chart, dpi=180, facecolor="white")
    plt.close(figure)

    false_positive_rate, true_positive_rate, _ = roc_curve(y_test, probabilities)
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.plot(
        false_positive_rate,
        true_positive_rate,
        color=colors["teal"],
        linewidth=2.5,
        label=f"Logistic regression (AUC {auc:.4f})",
    )
    axis.plot([0, 1], [0, 1], color="#9AA6B2", linestyle="--", linewidth=1)
    selected = _operating_metrics(y_test, probabilities, THRESHOLD)
    selected_false_positive_rate = selected["flagged_share"] * (
        1 - selected["precision"]
    ) / (1 - y_test.mean())
    axis.scatter(
        [selected_false_positive_rate],
        [selected["recall"]],
        color=colors["orange"],
        edgecolor="white",
        linewidth=1.2,
        s=65,
        zorder=3,
        label=f"Cutoff {THRESHOLD:.2f}",
    )
    axis.set(
        xlabel="False-positive rate",
        ylabel="True-positive rate (recall)",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    axis.grid(alpha=0.2)
    axis.legend(frameon=False, loc="lower right", fontsize=8)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    roc_chart = destination / "roc.png"
    figure.savefig(roc_chart, dpi=180, facecolor="white")
    plt.close(figure)

def main() -> None:
    if not REPORT_PATH.exists():
        raise FileNotFoundError(f"Report template not found: {REPORT_PATH}")
    if not ORIGINAL_REPORT_PATH.exists():
        raise FileNotFoundError(
            f"Original cover image source not found: {ORIGINAL_REPORT_PATH}"
        )

    raw_train_data = pd.read_csv("train.csv")
    raw_test_data = pd.read_csv("test.csv")
    train_quality = summarize_applicant_data_quality(raw_train_data)
    test_quality = summarize_applicant_data_quality(raw_test_data)
    train_data = deduplicate_applicants(raw_train_data)
    test_data = deduplicate_applicants(raw_test_data)
    weekday_matches, weekday_rows = iso_weekday_agreement(train_data)
    train_ids = set(raw_train_data["applicant_id_hash"].dropna())
    test_ids = set(raw_test_data["applicant_id_hash"].dropna())
    shared_applicants = len(train_ids.intersection(test_ids))
    recent_delinquency_without_recency = int(
        (
            train_data["months_since_last_delinquency"].isna()
            & train_data["num_delinquencies_2yr"].gt(0)
        ).sum()
    )
    loan_book = pd.read_csv("loan_book.csv")
    combined_splits = pd.concat(
        [raw_train_data, raw_test_data],
        ignore_index=True,
    )
    loan_book_matches_splits = (
        len(loan_book) == len(combined_splits)
        and pd.util.hash_pandas_object(
            loan_book,
            index=False,
        ).value_counts().sort_index().equals(
            pd.util.hash_pandas_object(
                combined_splits,
                index=False,
            ).value_counts().sort_index()
        )
    )
    model = joblib.load("model.pkl")
    y_test = test_data["default_flag"].astype(int).to_numpy()
    probabilities = model.predict_proba(
        test_data.drop(columns=["default_flag"])
    )[:, 1]
    auc = roc_auc_score(y_test, probabilities)
    gini = 2 * auc - 1
    threshold_metrics = _operating_metrics(y_test, probabilities, THRESHOLD)
    threshold_predictions = (probabilities >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_test,
        threshold_predictions,
        labels=[0, 1],
    ).ravel()

    presentation = Presentation(str(REPORT_PATH))
    _remove_previous_generated_slides(presentation)
    slides = presentation.slides
    text_updates = {
        (1, "TextBox 24"): f"{auc:.4f}",
        (1, "TextBox 25"): f"Gini {gini:.4f}",
        (1, "TextBox 28"): f"{threshold_metrics['accuracy']:.2%}",
        (1, "TextBox 30"): f"{threshold_metrics['precision']:.2%}",
        (1, "TextBox 32"): f"{threshold_metrics['recall']:.2%}",
        (1, "TextBox 34"): f"{2 * threshold_metrics['precision'] * threshold_metrics['recall'] / (threshold_metrics['precision'] + threshold_metrics['recall']):.4f}",
        (
            1,
            "TextBox 36",
        ): (
            f"{int(threshold_predictions.sum()):,} applicants flagged "
            f"({threshold_metrics['flagged_share']:.1%}). Moving the cutoff "
            "changes the flags, not AUC or Gini."
        ),
        (1, "TextBox 2"): "The model ranks risk; the cutoff changes the decision count.",
        (1, "TextBox 15"): "Default is the minority outcome in this dataset",
        (
            2,
            "TextBox 18",
        ): f"{recent_delinquency_without_recency:,} applicants",
        (
            2,
            "TextBox 21",
        ): (
            f"Blank recency is unknown. "
            f"{train_quality['varying_loan_amount_groups']:,} repeated IDs have "
            "different loan amounts; keeping one row per applicant is my assumption."
        ),
        (
            2,
            "TextBox 22",
        ): (
            f"Date and weekday match in {weekday_matches / weekday_rows:.1%} "
            "of checked rows; I left both fields out. "
            + (
                "loan_book.csv repeats train/test, not a third sample."
                if loan_book_matches_splits
                else "loan_book.csv differs from the supplied train/test rows."
            )
        ),
        (
            3,
            "TextBox 9",
        ): f"Portfolio baseline: {train_data['default_flag'].mean():.2%} in unique training applicants.",
        (
            3,
            "TextBox 14",
        ): f"{int(train_data['annual_income'].gt(500000).sum()):,} applicants above 500,000",
        (
            3,
            "TextBox 17",
        ): f"{int(train_data['loan_amount'].gt(200000).sum()):,} applicants above 200,000",
        (
            3,
            "TextBox 22",
        ): "I used log1p to reduce financial skew while keeping high values.",
        (
            3,
            "TextBox 23",
        ): "I use grouped default rates and WoE/IV in EDA, not as model encodings.",
        (
            4,
            "TextBox 33",
        ): "I use loan-to-income and debt-stress ratios, plus log1p transforms to reduce financial skew.",
        (
            4,
            "TextBox 34",
        ): "I keep missing delinquency recency as unknown. The pipeline learns its median imputation and missingness indicator from training data.",
        (
            4,
            "TextBox 35",
        ): "I exclude IDs, the split marker, and inconsistent date fields. WoE is not used to encode the model.",
        (
            5,
            "TextBox 9",
        ): f"AUC {auc:.4f}  ·  Gini {gini:.4f}  ·  test default prevalence {y_test.mean():.2%}",
        (5, "TextBox 12"): f"{threshold_metrics['accuracy']:.2%}",
        (5, "TextBox 14"): f"{threshold_metrics['precision']:.2%}",
        (5, "TextBox 16"): f"{threshold_metrics['recall']:.2%}",
        (5, "TextBox 22"): f"{tn:,}",
        (5, "TextBox 24"): f"{fp:,}",
        (5, "TextBox 27"): f"{fn:,}",
        (5, "TextBox 29"): f"{tp:,}",
        (
            5,
            "TextBox 30",
        ): (
            f"{int(threshold_predictions.sum()):,} applicants flagged "
            f"({threshold_metrics['flagged_share']:.1%}). These cutoff-based "
            "results are not a lending-policy recommendation."
        ),
        (
            6,
            "TextBox 10",
        ): f"{_operating_metrics(y_test, probabilities, 0.15)['recall']:.1%}",
        (
            6,
            "TextBox 12",
        ): f"{_operating_metrics(y_test, probabilities, 0.15)['precision']:.1%}",
        (
            6,
            "TextBox 16",
        ): (
            f"At 0.35, {int(threshold_predictions.sum()):,} test applicants are "
            "flagged. The app updates its counts and threshold metrics when I move the slider."
        ),
        (
            7,
            "TextBox 8",
        ): (
            "• Test on a later time period\n"
            "• Check probability calibration and stability\n"
            "• Set a cutoff using real business costs\n"
            "• Review proxy features and keep human oversight"
        ),
        (
            7,
            "TextBox 11",
        ): (
            "I used train.csv and test.csv for this analysis. The code is in "
            "pipeline.py, app.py, train_model.py and build_report.py."
        ),
        (2, "TextBox 2"): "I checked missing values and repeated applicants before fitting.",
        (3, "TextBox 2"): "The group differences I found are descriptive, not causal.",
        (4, "TextBox 2"): "I fitted preprocessing inside the training pipeline.",
        (5, "TextBox 2"): (
            f"At {THRESHOLD:.2f}, the model flags "
            f"{int(threshold_predictions.sum()):,} applicants and catches "
            f"{threshold_metrics['recall']:.1%} of defaults."
        ),
        (6, "TextBox 2"): "The slider changes the flags, not the fitted model.",
        (6, "TextBox 14"): "Lower cutoffs catch more defaults but also flag more non-defaults. I have not set a lending policy.",
        (7, "TextBox 2"): "What this model shows—and what I still need to check.",
        (7, "TextBox 10"): "These results do not prove profit, causation, fairness, or a suitable approval policy. LightGBM is not the final model.",
    }
    for (slide_index, shape_name), text in text_updates.items():
        _set_named_text(slides[slide_index], shape_name, text)

    quality_slide = slides[2]
    callout_background = next(
        shape
        for shape in quality_slide.shapes
        if shape.name == "Rounded Rectangle 20"
    )
    callout_background.top = Inches(5.55)
    callout_background.height = Inches(0.82)
    callout_text = next(
        shape
        for shape in quality_slide.shapes
        if shape.name == "TextBox 21"
    )
    callout_text.top = Inches(5.62)
    callout_text.height = Inches(0.66)
    for paragraph in callout_text.text_frame.paragraphs:
        for run in paragraph.runs:
            run.font.size = Pt(10)
    quality_note = next(
        shape
        for shape in quality_slide.shapes
        if shape.name == "TextBox 22"
    )
    quality_note.top = Inches(6.57)
    quality_note.height = Inches(0.32)
    for paragraph in quality_note.text_frame.paragraphs:
        for run in paragraph.runs:
            run.font.size = Pt(8)

    original_presentation = Presentation(str(ORIGINAL_REPORT_PATH))
    cover_pictures = [
        shape
        for shape in original_presentation.slides[0].shapes
        if shape.shape_type == MSO_SHAPE_TYPE.PICTURE
    ]
    if len(cover_pictures) != 1:
        raise ValueError("Expected one credit-risk image on the original cover.")

    for slide_index in range(1, 7):
        _set_named_text(
            slides[slide_index],
            "TextBox 5",
            f"{slide_index + 1:02d} / 10",
        )
    conclusion_slide = slides[7]
    page_labels = [
        shape
        for shape in conclusion_slide.shapes
        if shape.has_text_frame and shape.text.strip() == "08 / 10"
    ]
    if page_labels:
        _set_text(page_labels[0], "08 / 10")
        for duplicate in page_labels[1:]:
            conclusion_slide.shapes._spTree.remove(duplicate._element)
    else:
        _add_textbox(
            conclusion_slide,
            "08 / 10",
            11.65,
            7.10,
            1.0,
            0.20,
            size=8,
            color=COLORS["muted"],
        )

    decision_table = next(
        shape.table for shape in slides[6].shapes if shape.has_table
    )
    for row_index, cutoff in enumerate(OPERATING_THRESHOLDS, start=1):
        metrics = _operating_metrics(y_test, probabilities, cutoff)
        row_values = (
            f"{cutoff:.2f}",
            f"{metrics['flagged_share']:.1%}",
            f"{metrics['precision']:.1%}",
            f"{metrics['recall']:.1%}",
            f"{metrics['accuracy']:.1%}",
        )
        for cell, value in zip(decision_table.rows[row_index].cells, row_values):
            _set_text(cell, value)

    with tempfile.TemporaryDirectory() as temp_dir:
        chart_directory = Path(temp_dir)
        _make_charts(
            train_data,
            y_test,
            probabilities,
            auc,
            chart_directory,
        )
        _replace_only_picture(slides[3], chart_directory / "ownership.png")
        _replace_only_picture(slides[5], chart_directory / "roc.png")

    _redesign_cover(slides[0], cover_pictures[0], len(train_data), auc)
    _add_research_slide(presentation)
    _add_equation_slide(
        presentation,
        pd.read_csv("final_model_coefficients.csv"),
    )
    presentation.save(REPORT_PATH)

    print(
        f"Updated {REPORT_PATH} from {len(train_data):,} unique training "
        f"applicants and {len(test_data):,} unique test applicants "
        f"(AUC {auc:.4f}; cutoff {THRESHOLD:.2f}; "
        f"shared IDs {shared_applicants:,}; repeated-ID loan-amount groups "
        f"{train_quality['varying_loan_amount_groups']:,}/"
        f"{test_quality['varying_loan_amount_groups']:,})."
    )


if __name__ == "__main__":
    main()