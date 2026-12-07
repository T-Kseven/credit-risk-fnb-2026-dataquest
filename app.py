

import streamlit as st
import subprocess
import os
import sys

st.set_page_config(
    page_title="DataQuest 2026: Scorecard Engine",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- AUTOMATIC PIPELINE TRIGGER ---
def run_pipeline():
    if not os.path.exists("model.pkl"):
        st.info("Artifacts not found. Running training pipeline...")
        try:
            subprocess.run([sys.executable, "train_model.py"], check=True)
            st.success("Training complete! Model artifacts ready.")
        except subprocess.CalledProcessError as e:
            st.error(f"Pipeline failed: {e}")

# Call the function once at startup
run_pipeline()

# --- APP CONTINUES NORMALLY ---
# (Your existing app code follows...)

# ==============================================================================
# app.py - DATAQUEST 2026 INTERACTIVE SCORING ENGINE & EDA PLATFORM
# ==============================================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from eda_utils import (
    calculate_woe_iv,
    iso_weekday_agreement,
    summarize_applicant_data_quality,
)
from pipeline import deduplicate_applicants

# 2. CACHE ASSETS AND LOAD DATA FILES SAFELY
@st.cache_data(show_spinner="Training challenger model...")
def fit_challenger_predict(
    X_train,
    y_train,
    X_eval,
    model_fingerprint,
    _credit_model,
):
    """Train LightGBM on the fitted sklearn feature space and cache its scores."""
    from lightgbm import LGBMClassifier

    feature_engineering = _credit_model.named_steps["feature_engineering"]
    preprocessor = _credit_model.named_steps["preprocessor"]
    X_train = preprocessor.transform(feature_engineering.transform(X_train))
    X_eval = preprocessor.transform(feature_engineering.transform(X_eval))

    challenger = LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        random_state=42,
        class_weight="balanced",
        verbose=-1,
    )
    challenger.fit(X_train, y_train)
    return challenger.predict_proba(X_eval)[:, 1]


@st.cache_data
def load_datasets():
    """Load the supplied labelled datasets without substituting mock data."""
    try:
        train_data = pd.read_csv("train.csv")
        test_data = pd.read_csv("test.csv")
    except FileNotFoundError as error:
        st.error(
            "Required train.csv or test.csv is missing from the project directory. "
            f"Details: {error}"
        )
        st.stop()
    return train_data, test_data

@st.cache_resource
def load_serialized_models():
    """Load a fitted sklearn pipeline, retraining legacy/incompatible artifacts."""

    def load_and_check():
        loaded_model = joblib.load("model.pkl")
        if not isinstance(loaded_model, Pipeline):
            raise ValueError("The saved model is not a fitted sklearn Pipeline.")
        if os.path.exists("test.csv"):
            sample = pd.read_csv("test.csv", nrows=1)
            loaded_model.predict_proba(
                sample.drop(columns=["default_flag"], errors="ignore")
            )
        return loaded_model

    try:
        return load_and_check()
    except (AttributeError, FileNotFoundError, ImportError, KeyError, ValueError) as artifact_error:
        st.warning(
            f"Model artifacts are missing or incompatible ({artifact_error}). "
            "Retraining the model with the active Python environment."
        )
        try:
            subprocess.run([sys.executable, "train_model.py"], check=True)
            return load_and_check()
        except subprocess.CalledProcessError as training_error:
            st.error(f"Model retraining failed: {training_error}")
            return None

# Asset execution layer
df_train, df_test = load_datasets()
model = load_serialized_models()
if model is None:
    st.error("The fitted model is unavailable; stop the app after the training error above.")
    st.stop()

# 3. SIDEBAR NAVIGATION CONTROLS
with st.sidebar:
    st.title("DataQuest 2026")
    st.markdown("### Interpretable Credit Risk Model")
    st.markdown("---")

    page = st.sidebar.radio(
        "Select Component:",
        [
            "1. Research Section",
            "2. Interactive EDA Tool (Task 1)",
            "3. Model Evaluation (Task 2)"
        ]
    )
    st.markdown("---")
    st.caption("Retail Credit Analytics Team | May 2026")


# ==============================================================================
# PAGE 1: RESEARCH & CREDIT MODELING CONCEPTS
# ==============================================================================
if page == "1. Research Section":
    st.title("Core Credit Risk and Generalized Linear Models Research")
    st.markdown("This section documents the foundational statistical learning and credit scoring concepts driving our model development architecture to satisfy regulatory transparency criteria.")
    st.markdown("---")
    
    # Create Sub-Tabs within the Research Section
    res_tab1, res_tab2, res_tab3, res_tab4, res_tab5, res_tab6 = st.tabs([
        "GLM vs. Non-Linear Classifiers", 
        "Interpretability-Complexity Trade-off",
        "Bias-Variance and Overfitting",
        "WoE and Information Value (IV)", 
        "Key Performance Metrics",
        "Regulation and Fairness",
    ])
    
    # --------------------------------------------------------------------------
    # SUB-TAB 1: GLM VS NON-LINEAR
    # --------------------------------------------------------------------------
    with res_tab1:
        st.header("1. Generalised Linear Models (GLMs) vs. Non-Linear Models for Classification")
        
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Generalised Linear Models (GLMs)")
            st.markdown(r"""
            Logistic regression is the primary example of a GLM for binary classification. It models the probability $p(X) = \Pr(Y = 1 \mid X)$ that an observation belongs to a particular class (e.g., Default). The logistic function ensures outputs are always bounded between 0 and 1, solving the problem faced by linear regression which can predict probabilities below 0 or above 1.
            
            **The Logistic Function (produces an S-shaped curve):**
            """)
            st.latex(r"p(X) = \frac{e^{\beta_0 + \beta_1 X}}{1 + e^{\beta_0 + \beta_1 X}}")
            st.markdown(r"""
            The model transforms this probability using the **logit (log odds) function**, making the relationship linear in the predictors:
            """)
            st.latex(r"\ln\left( \frac{p(X)}{1 - p(X)} \right) = \beta_0 + \beta_1 X")
            st.markdown(r"""
            The left-hand side is called the **log odds** or **logit**. Increasing $X$ by one unit changes the log odds by $\beta_1$, or equivalently multiplies the odds by $e^{\beta_1}$. The odds are defined as:
            """)
            st.latex(r"\text{Odds} = \frac{p(X)}{1 - p(X)}")
            st.markdown(r"""
            Odds can take any value between $0$ and $\infty$. Values close to 0 indicate a very low probability of the default event, while values close to $\infty$ indicate a very high probability.
            
            **Estimation:** GLMs use Maximum Likelihood Estimation (MLE). The likelihood function is defined as:
            """)
            st.latex(r"\ell(\beta_0, \beta_1) = \prod_{i: y_i=1} p(x_i) \times \prod_{i': y_{i'}=0} (1 - p(x_{i'}))")
            st.markdown(r"""
            The estimates $\hat{\beta}_0$ and $\hat{\beta}_1$ are chosen to maximise this function, making the observed outcomes most probable. This is fundamentally different from linear regression, which uses least squares.
            
            **Characteristics of GLMs:**
            * Assume a specific linear relationship between the transformed response (log odds) and features.
            * Parametric structure with a fixed parameter space.
            * Coefficients have direct, interpretable meanings as changes in log odds.
            * Limited flexibility but highly transparent for compliance purposes.
            """)

        with col2:
            st.subheader("Non-Linear Models")
            st.markdown(r"""
            Methods such as Support Vector Machines (with non-linear kernels), Bagging, Boosting, Decision Trees, and Deep Learning are non-linear classifiers.
            
            **Key Characteristics:**
            * Can model complex, non-linear decision boundaries without assuming a specific functional form.
            * Highly flexible and can capture intricate, deep feature-to-feature interactions automatically.
            * Require intensive regularization and careful validation tuning to avoid overfitting (fitting to noise rather than signal).
            * Often achieve higher predictive accuracy but at the direct cost of structural transparency and interpretability.
            """)
            
            # Summary Table Comparison
            st.markdown("### Comparison Table")
            diff_matrix = {
                "Aspect": ["Decision Boundary", "Functional Form", "Parameters", "Overfitting Risk", "Interpretability"],
                "GLM (Logistic Regression)": ["Linear in log-odds space", "Assumed (S-curve)", "Small number, interpretable", "Low", "High"],
                "Non-Linear Models": ["Non-linear, flexible", "Learned from data", "Large number, non-interpretable", "High (requires regularisation)", "Low to very low"]
            }
            st.table(pd.DataFrame(diff_matrix))

    # --------------------------------------------------------------------------
    # SUB-TAB 2: INTERPRETABILITY VS COMPLEXITY
    # --------------------------------------------------------------------------
    with res_tab2:
        st.header("2. The Balance Between Interpretability and Complexity")
        st.markdown("---")
        
        # Dynamic ISL Trade-Off chart
        tradeoff_data = pd.DataFrame({
            "Method": ["Subset Selection", "Lasso", "Least Squares", "Generalized Additive Models", "Trees", "Bagging, Boosting", "Support Vector Machines", "Deep Learning"],
            "Flexibility": [1.5, 2.0, 4.0, 5.5, 6.0, 7.5, 8.0, 9.0],
            "Interpretability": [9.0, 8.5, 6.5, 5.0, 4.7, 2.5, 1.5, 1.0],
            "Category": ["Linear / Regularized", "Linear / Regularized", "Linear / Regularized", "Semi-Parametric", "Non-Linear Ensembles", "Non-Linear Ensembles", "Non-Linear Ensembles", "Black-Box Network"]
        })

        fig_isl = px.scatter(
            tradeoff_data,
            x="Flexibility",
            y="Interpretability",
            text="Method",
            color="Category",
            labels={"Flexibility": "Flexibility (Model Complexity) →", "Interpretability": "← Interpretability"},
            title="The Trade-off Between Flexibility and Interpretability (Reference from ISLR (Introduction to statistical learning))",
            color_discrete_sequence=["#2980b9", "#16a085", "#e67e22", "#c0392b"]
        )
        
        # FIX: Changed text position, removed hardcoded dark borders, and let template dictate backgrounds
        fig_isl.update_traces(textposition='top center', marker=dict(size=12))
        fig_isl.update_layout(
            xaxis=dict(showgrid=True, zeroline=False, showticklabels=False, range=[0, 11]),
            yaxis=dict(showgrid=True, zeroline=False, showticklabels=False, range=[0, 11]),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            height=500,
            font=dict(size=13)  # Streamlit will handle light or dark mode 
        )
        # use_container_width fills layout beautifully
        st.plotly_chart(fig_isl, width="stretch")
        
        st.markdown(r"""
        ### Findings 
        A fundamental trade-off exists between model interpretability and flexibility (complexity). As the flexibility of a mathematical method increases, its semantic interpretability generally decreases. *[Reference Framework: An Introduction to Statistical Learning (ISLR)]*
        
        * **Why Choose Less Flexible Models?** If the primary analytical goal is **inference** (understanding clear relationships between financial risk variables), restrictive models are much more interpretable. For example, in logistic regression, the coefficient $\beta_1$ directly tells us how a one-unit change in $X$ affects the log odds of the outcome. This transparency makes it easy to understand, verify, and explain the model's exact behavior to risk managers, internal credit committees, and banking regulators.
        * **Why Choose More Flexible Models?** If the goal is purely prediction and interpretability is not a business priority, more flexible models may achieve higher cross-validated accuracy. However, surprisingly, less flexible methods can sometimes predict better on unseen test holdouts due to reasons explored in the next section (the Bias-Variance Trade-off).
        """)

    # --------------------------------------------------------------------------
    # SUB-TAB 3: BIAS-VARIANCE TRADE-OFF & OVERFITTING
    # --------------------------------------------------------------------------
    with res_tab3:
        st.header("3. The Bias-Variance Trade-off")
        st.markdown("---")
        
        # Graph of a U-shaped Train vs Test error curve
        flex_domain = np.linspace(1, 10, 100)
        train_error = 15 * np.exp(-0.35 * flex_domain) + 1.5
        test_error = 12 * np.exp(-0.4 * flex_domain) + 0.15 * (flex_domain - 4)**2 + 2.5
        
        fig_bv = go.Figure()
        fig_bv.add_trace(go.Scatter(x=flex_domain, y=train_error, name="Training Error (Bias^2)", line=dict(color="#2bc0e4", width=3, dash="dash")))
        fig_bv.add_trace(go.Scatter(x=flex_domain, y=test_error, name="Expected Test MSE", line=dict(color="#e55d87", width=4)))
        
        fig_bv.add_vline(x=4.2, line_dash="dot", line_color="grey")
        fig_bv.add_annotation(
            x=4.2, y=max(test_error),
            text="Optimal Flexibility Point",
            showarrow=False,
            yshift=10,
            font=dict(size=12)
        )
        
        fig_bv.update_layout(
            title="The Typical U-shape Observed in Test MSE Curves",
            xaxis_title="Model Flexibility (Complexity) →",
            yaxis_title="Mean Squared Error (MSE) / Loss →",
            xaxis=dict(showticklabels=False),
            yaxis=dict(showticklabels=False),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            height=450
        )
        st.plotly_chart(fig_bv, width="stretch")
        
        st.markdown(r"""
        ### Mathematical Decomposition of Test Error
        The expected test Mean Squared Error ($MSE$) for a given unseen observation $x_0$ can always be mathematically decomposed into the sum of three fundamental quantities *[Source: ISLR Chapter 2.2]*:
        """)
        
        st.latex(r"E\left( y_0 - \hat{f}(x_0) \right)^2 = \text{Var}\left(\hat{f}(x_0)\right) + \left[\text{Bias}\left(\hat{f}(x_0)\right)\right]^2 + \text{Var}(\epsilon)")
        
        st.markdown(r"""
        Where:
        * $\text{Var}\left(\hat{f}(x_0)\right)$ represents the **Variance**: The amount by which our model estimate $\hat{f}$ would change if it were estimated using a completely different training dataset. Highly flexible models exhibit high variance; minor changes in data result in drastically altered models.
        * $\left[\text{Bias}\left(\hat{f}(x_0)\right)\right]^2$ represents the **Bias**: The systematic error introduced by approximating a complex, real-world function using a simplified statistical model (e.g., assuming a strictly linear relationship in logistic regression when the underlying relationship is non-linear).
        * $\text{Var}(\epsilon)$ represents the **Irreducible Error**: The inherent variance associated with unobserved noise in the data generating process. This serves as an absolute lower bound that no model can ever beat.
        
        ### Underfitting vs. Overfitting
        To minimize the expected test error, we must select an optimal modeling method that simultaneously achieves **low variance** and **low bias**. 
        
        * **Underfitting (Low Flexibility, High Bias):** Restrictive parametric models (like baseline linear classifiers) are highly stable across different datasets (low variance) but lack the mathematical freedom to capture real relationships, leading to high bias. 
        * **Overfitting (High Flexibility, High Variance):** When a model is too flexible, it aggressively chases every single training point. It minimizes training error effectively but starts fitting to random noise rather than the true underlying distribution. When evaluated on unseen test data, its performance drops drastically, leading to a surge in the **U-shaped Test MSE curve**.
        """)

    # --------------------------------------------------------------------------
    # SUB-TAB 4: WOE & IV
    # --------------------------------------------------------------------------
    with res_tab4:
        st.header("4. Weights of Evidence (WoE) & Information Value (IV)")
        st.markdown(r"""
        These are essential preprocessing techniques used in standard industrial credit scorecard development. They transform categorical or binned continuous variables to perfectly align with logistic regression assumptions while capturing non-linear relationships. *[Methodology Source: UCAnalytics Credit Risk Case Framework]*
        
        ### Weight of Evidence (WoE)
        WoE measures the predictive strength of an independent predictor for a given group (coarse class). It directly compares the distribution of good outcomes to bad outcomes within that specific bin.
        """)
        
        st.latex(r"WoE_i = \ln\left( \frac{\text{Distribution Good}_i}{\text{Distribution Bad}_i} \right)")
        
        st.markdown(r"""
        Where:
        * $\text{Distribution Good}_i = \frac{\text{Number of Good outcomes in Group } i}{\text{Total Good outcomes in dataset}}$
        * $\text{Distribution Bad}_i = \frac{\text{Number of Bad outcomes in Group } i}{\text{Total Bad outcomes in dataset}}$
        
        **Properties of WoE:**
        * **Positive WoE**: Indicates a higher proportion of goods than bads (lower credit risk cohort).
        * **Negative WoE**: Indicates a higher proportion of bads than goods (higher credit risk cohort).
        * **WoE = 0**: Means the group has the exact same proportion as the overall population.
        
        ### Information Value (IV)
        IV quantifies the overall predictive power of a variable for distinguishing between two outcome classes. It is calculated by summing the weighted WoE across all binned groups:
        """)
        
        st.latex(r"IV = \sum_{i=1}^{k} \left( \text{Distribution Good}_i - \text{Distribution Bad}_i \right) \times WoE_i")
        
        st.markdown("### Rule of Thumb for Variable Selection using IV")
        iv_matrix = {
            "IV Range": ["< 0.02", "0.02 to 0.10", "0.10 to 0.30", "0.30 to 0.50", "> 0.50"],
            "Predictive Power": ["Useless for prediction", "Weak predictor", "Medium predictor", "Strong predictor", "Suspicious / Too Good to be True (Possible Data Leakage)"]
        }
        st.table(pd.DataFrame(iv_matrix))

    # --------------------------------------------------------------------------
    # SUB-TAB 5: PERFORMANCE METRICS
    # --------------------------------------------------------------------------
    with res_tab5:
        st.header("5. Key Performance Metrics for Credit Classification")
        st.markdown("""
        Credit scoring classification models must be evaluated using metrics that look beyond simple accuracy due to the highly imbalanced nature of real-world loan books (where defaults are typically rare events).
        """)
        st.markdown("---")
        
        m_col1, m_col2 = st.columns(2)
        with m_col1:
            st.subheader("Global Discrimination Metrics")
            
            st.markdown(r"#### **Accuracy**")
            st.latex(r"\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}")
            st.markdown("""
            * **What it measures:** The proportion of total predictions (both defaults and non-defaults) that the model identified correctly.
            * **Why it is used:** It provides a basic, intuitive snapshot of performance. However, in credit risk applications, it is **highly misleading** because loan books are heavily imbalanced (e.g., a 2% default rate means a naive model that predicts 'No Default' for everyone achieves 98% accuracy while failing completely as a risk management tool).
            """)
            
            st.markdown(r"#### **AUC (Area Under the ROC Curve)**")
            st.latex(r"\text{AUC} = \int_{0}^{1} \text{TPR}(\text{FPR}) \, d(\text{FPR})")
            st.markdown("""
            * **What it measures:** The probability that a randomly chosen default case will be assigned a higher risk probability by the model than a randomly chosen non-default case.
            * **Why it is used:** It measures the model's fundamental sorting ability across all potential decision thresholds. It remains entirely unaffected by class imbalance, making it the industry benchmark for comparing model rank-ordering power.
            """)
            
            st.markdown(r"#### **Gini Coefficient**")
            st.latex(r"\text{Gini} = 2 \times \text{AUC} - 1")
            st.markdown("""
            * **What it measures:** The mathematical area between the model's ROC curve and a random guessing baseline, standardized against a perfect model's capacity.
            * **Why it is used:** This is a legacy convention widely demanded by banking executives and internal regulators. It normalizes discrimination quality onto a transparent scale where 0 represents useless random guessing and 1 represents absolute separation.
            """)

        with m_col2:
            st.subheader("Cost and Threshold Metrics")
            
            st.markdown(r"#### **Precision**")
            st.latex(r"\text{Precision} = \frac{TP}{TP + FP}")
            st.markdown("""
            * **What it measures:** Out of all applications flagged or rejected as defaults by the model, the exact proportion that truly would have defaulted.
            * **Why it is used:** It gauges the efficiency of your credit approval filters. Low precision indicates that your model is generating high false-alarm rates, leading to conservative lending, alienation of creditworthy applicants, and lost interest revenue.
            """)
            
            st.markdown(r"#### **Recall (Sensitivity)**")
            st.latex(r"\text{Recall} = \frac{TP}{TP + FN}")
            st.markdown("""
            * **What it measures:** The proportion of actual defaulters that the model successfully catches and flags out of the entire pool of bad debt accounts.
            * **Why it is used:** It directly reflects capital protection. In commercial credit portfolios, a false negative (failing to identify a borrower who defaults) is exponentially more expensive than a false positive. High recall directly minimizes catastrophic bad debt write-offs.
            """)
            
            st.markdown(r"#### **F1 Score**")
            st.latex(r"F_1 = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}")
            st.markdown("""
            * **What it measures:** The harmonic mean balancing both precision and recall into a singular, unified optimization number.
            * **Why it is used:** It evaluates how well a model optimizes the fundamental operational compromise in retail banking: maximizing lending volume (precision) while minimizing bad debt charges (recall).
            """)

    with res_tab6:
        st.header("6. Features Requiring Regulatory and Fairness Review")
        st.warning(
            "The dataset is simulated and not tied to a jurisdiction. These are "
            "review triggers, not a conclusion that a feature is unlawful."
        )
        st.markdown("""
        * **Age** is a direct demographic characteristic and may be restricted or
          require specific justification under local lending and equality rules.
        * **Region** and **home ownership** can act as proxies for protected or
          socio-economic groups, even when they are not protected attributes
          themselves.
        * **Email-domain type** and **phone verification** may reflect access,
          income, or digital-inclusion differences rather than creditworthiness.

        Before operational use, review the legal basis and legitimate purpose for
        each feature, measure outcomes across relevant groups, document any
        exclusions or mitigations, and retain human oversight. Predictive
        association in this simulated dataset is not evidence of causation or
        fairness.
        """)
# ==============================================================================
# PAGE 2: ADVANCED INTERACTIVE EDA TOOL (FULL FIXED VERSION)
# ==============================================================================

elif "2. Interactive EDA Tool" in page:

    # ==========================================================================
    # IMPORTS
    # ==========================================================================

    import pandas as pd
    import numpy as np

    import plotly.express as px
    import plotly.graph_objects as go

    import matplotlib.pyplot as plt
    import seaborn as sns


    # ==========================================================================
    # PAGE TITLE
    # ==========================================================================

    st.title("Advanced Interactive Exploratory Data Analysis Dashboard")

    st.markdown("""
    This interactive EDA environment supports:

    - Data quality inspection
    - Missing value diagnostics
    - Numerical distribution profiling
    - Category analysis
    - Feature interaction analysis
    - Correlation exploration
    - Target relationship analysis
    - Outlier inspection
    """)

    st.markdown("---")

    # ==========================================================================
    # DATA CLEANING FUNCTION
    # ==========================================================================

    def preprocess_credit_data_eda(data):
        """Normalize display labels while preserving raw numeric values and nulls."""
        data = data.drop(
            columns=["set", "applicant_id_hash", "branch_code_id"],
            errors="ignore",
        ).copy()
        replacements = {
            "home_ownership": {"renting": "rent", "owner": "own"},
            "loan_purpose": {
                "debt consolidation": "debt_consolidation",
                "home improvement": "home_improvement",
                "major purchase": "major_purchase",
                "small business": "small_business",
            },
        }
        category_columns = data.select_dtypes(
            include=["object", "string"]
        ).columns
        for column in category_columns:
            values = (
                data[column]
                .astype("string")
                .str.lower()
                .str.strip()
                .replace({"": pd.NA, "nan": pd.NA, "none": pd.NA})
            )
            if column in replacements:
                values = values.replace(replacements[column])
            data[column] = values.fillna("(Missing)").astype(object)

        if "application_date" in data.columns:
            data["application_date"] = pd.to_datetime(
                data["application_date"],
                format="mixed",
                dayfirst=True,
                errors="coerce",
            )
        return data

    # ==========================================================================
    # LOAD DATA
    # ==========================================================================

    target_src = deduplicate_applicants(df_train)

    # ==========================================================================
    # APPLY CLEANING PIPELINE
    # ==========================================================================

    quality_df = target_src.copy()
    pipeline_active = st.checkbox(
        "Prepare EDA view (normalize categories only)",
        value=True
    )

    if pipeline_active:

        analysis_df = preprocess_credit_data_eda(
            target_src
        )

    else:

        analysis_df = target_src.copy()

    # ==========================================================================
    # FORCE NUMERIC TYPE CONVERSION
    # Prevent numeric variables from being interpreted as objects
    # ==========================================================================

    possible_numeric_cols = [

        'age',
        'annual_income',
        'loan_amount',
        'credit_utilisation_pct',
        'dti_ratio',
        'employment_length_years',
        'interest_rate',
        'num_open_accounts',
        'num_delinquencies_2yr',
        'total_revolving_balance'
    ]

    for col in possible_numeric_cols:

        if col in analysis_df.columns:

            analysis_df[col] = pd.to_numeric(
                analysis_df[col],
                errors='coerce'
            )

    # ==========================================================================
    # OPTIONAL TARGET FILTER
    # ==========================================================================

    if "default_flag" in analysis_df.columns:
        target_filter = st.selectbox(
            "Applicant segment",
            ["All applicants", "Non-defaults only", "Defaults only"],
            help="Filter the EDA views to compare default and non-default applicants.",
        )
        if target_filter == "Non-defaults only":
            analysis_df = analysis_df[analysis_df["default_flag"] == 0].copy()
            quality_df = quality_df[quality_df["default_flag"] == 0].copy()
        elif target_filter == "Defaults only":
            analysis_df = analysis_df[analysis_df["default_flag"] == 1].copy()
            quality_df = quality_df[quality_df["default_flag"] == 1].copy()

        if analysis_df.empty:
            st.warning("No rows are available for this applicant segment.")
            st.stop()

    chart_row_count = len(analysis_df)
    chart_sample_size = st.slider(
        "Rows used in EDA charts",
        min_value=1,
        max_value=chart_row_count,
        value=min(10000, chart_row_count),
        step=max(1, chart_row_count // 100),
        help="A reproducible sample keeps interactive charts responsive. Data-quality counts still use all rows.",
    )
    if chart_sample_size < chart_row_count:
        active_df = analysis_df.sample(n=chart_sample_size, random_state=42)
        st.caption(
            f"Charts use a reproducible sample of {chart_sample_size:,} "
            f"of {chart_row_count:,} selected rows."
        )
    else:
        active_df = analysis_df

    # ==========================================================================
    # FEATURE DETECTION
    # ==========================================================================

    excluded_keywords = [
        'id',
        'hash',
        'branch',
        'account',
        'customer',
        'index'
    ]

    target_col = (
        'default_flag'
        if 'default_flag' in active_df.columns
        else None
    )

    plottable_columns = [

        c for c in active_df.columns

        if not any(
            kw in c.lower()
            for kw in excluded_keywords
        )
    ]

    # ==============================================================
    # NUMERICAL FEATURES
    # ==============================================================

    numeric_features = [

        c for c in active_df.select_dtypes(
            include=np.number
        ).columns

        if c in plottable_columns
    ]

    # ==============================================================
    # CATEGORICAL FEATURES
    # ==============================================================

    categorical_features = [

        c for c in active_df.columns

        if (
            c in plottable_columns
            and active_df[c].dtype == 'object'
        )
    ]

    all_features = (
        numeric_features +
        categorical_features
    )

    # ==========================================================================
    # TAB STRUCTURE
    # ==========================================================================

    tab_quality, tab_uni, tab_bi = st.tabs([
        "Data Quality",
        "Univariate",
        "Bivariate"
    ])

    # ==========================================================================
    # TAB 1 — DATA QUALITY
    # ==========================================================================

    with tab_quality:

        st.subheader("Dataset Diagnostics")

        source_quality = summarize_applicant_data_quality(df_train)
        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Raw training rows",
            f"{source_quality['source_rows']:,}"
        )

        c2.metric(
            "Unique applicants",
            f"{source_quality['unique_applicants']:,}"
        )

        c3.metric(
            "Exact duplicate rows",
            f"{source_quality['exact_duplicate_rows']:,}"
        )

        c4.metric(
            "Extra rows from repeated IDs",
            f"{source_quality['repeated_applicant_rows']:,}"
        )

        weekday_matches, weekday_rows = iso_weekday_agreement(target_src)
        train_ids = set(df_train["applicant_id_hash"].dropna())
        test_ids = set(df_test["applicant_id_hash"].dropna())
        integrity_checks = pd.DataFrame(
            [
                {
                    "Integrity check": "Repeated applicant-ID groups",
                    "Result": (
                        f"{source_quality['repeated_applicant_groups']:,}; "
                        f"{source_quality['varying_loan_amount_groups']:,} "
                        "with varying loan amounts"
                    ),
                },
                {
                    "Integrity check": "Conflicting target labels by applicant",
                    "Result": f"{source_quality['conflicting_target_groups']:,}",
                },
                {
                    "Integrity check": "Applicant IDs shared across train/test",
                    "Result": f"{len(train_ids.intersection(test_ids)):,}",
                },
                {
                    "Integrity check": "ISO date / recorded weekday matches",
                    "Result": (
                        f"{weekday_matches:,} / {weekday_rows:,} "
                        f"({weekday_matches / weekday_rows:.1%})"
                        if weekday_rows
                        else "No unambiguous ISO dates"
                    ),
                },
            ]
        )
        st.markdown("#### Source-level integrity checks")
        st.dataframe(
            integrity_checks,
            hide_index=True,
            width="stretch",
        )
        if source_quality["varying_loan_amount_groups"]:
            st.info(
                f"{source_quality['varying_loan_amount_groups']:,} repeated "
                "applicant IDs have different loan amounts. The current "
                "applicant-level workflow keeps the first row; confirm that "
                "these are duplicate applicants rather than distinct loan "
                "applications before operational use."
            )
        st.caption(
            "The supplied application weekday matches only a small fraction "
            "of unambiguous ISO dates. Both date fields are excluded from the "
            "logistic model."
        )

        st.markdown("---")

        quality_summary = pd.DataFrame({
            "Data type": quality_df.dtypes.astype(str),
            "Missing": quality_df.isna().sum(),
            "Missing (%)": (quality_df.isna().mean() * 100).round(2),
            "Unique values": quality_df.nunique(dropna=True),
        }).sort_values(["Missing (%)", "Unique values"], ascending=[False, True])

        st.markdown("#### Column-level quality summary")
        st.dataframe(quality_summary, width="stretch")

        if target_col:
            default_rate = quality_df[target_col].mean()
            st.metric("Default rate in current view", f"{default_rate:.2%}")

        # ==============================================================
        # MISSING VALUE ANALYSIS
        # ==============================================================

        missing_df = (
            quality_df.isnull()
            .sum()
            .reset_index()
        )

        missing_df.columns = [
            'Feature',
            'Missing'
        ]

        fig_missing = px.bar(
            missing_df,
            x='Feature',
            y='Missing',
            title='Missing Values by Feature'
        )

        st.plotly_chart(
            fig_missing,
            width="stretch"
        )

        # ==============================================================
        # NUMERICAL SUMMARY TABLE
        # ==============================================================

        summary = (
            active_df[numeric_features]
            .describe()
            .T
        )

        st.dataframe(
            summary,
            width="stretch"
        )

        if target_col and analysis_df[target_col].nunique(dropna=True) == 2:
            iv_rows = []
            for feature in all_features:
                _, information_value = calculate_woe_iv(
                    analysis_df,
                    feature,
                    target_col,
                )
                iv_rows.append(
                    {
                        "Feature": feature,
                        "Information Value": information_value,
                    }
                )
            iv_ranking = pd.DataFrame(iv_rows).sort_values(
                "Information Value",
                ascending=False,
            )
            st.markdown("#### Univariate Information Value ranking")
            st.caption(
                "Calculated on the full selected applicant cohort, not the "
                "chart sample. IV is descriptive only; it is not used for "
                "feature selection or target encoding in the model."
            )
            st.dataframe(
                iv_ranking.head(10).style.format(
                    {"Information Value": "{:.4f}"}
                ),
                hide_index=True,
                width="stretch",
            )
        else:
            st.info(
                "Information Value needs both defaults and non-defaults. "
                "Choose All applicants to view the univariate ranking."
            )
    # ==========================================================================
    # TAB 2 — UNIVARIATE ANALYSIS
    # ==========================================================================

    with tab_uni:

        st.subheader(
            "Single Feature Distribution Profiling"
        )

        selected_feature = st.selectbox(
            "Select Feature to Profile",
            all_features,
            key="uni_select"
        )

        # ==============================================================
        # NUMERICAL FEATURE ANALYSIS
        # ==============================================================

        if selected_feature in numeric_features:

            fig_hist = px.histogram(
                active_df,
                x=selected_feature,
                nbins=30,
                marginal="box",
                title=f"{selected_feature} Distribution"
            )

            st.plotly_chart(
                fig_hist,
                width="stretch"
            )

            fig, ax = plt.subplots(
                1,
                3,
                figsize=(15, 4)
            )

            sns.kdeplot(
                data=active_df,
                x=selected_feature,
                fill=True,
                ax=ax[0]
            )

            ax[0].set_title("KDE Density")

            sns.boxplot(
                x=active_df[selected_feature],
                ax=ax[1]
            )

            ax[1].set_title("Boxplot")

            sns.violinplot(
                x=active_df[selected_feature],
                ax=ax[2]
            )

            ax[2].set_title("Violin Distribution")

            st.pyplot(fig)

            plt.close(fig)

        # ==============================================================
        # CATEGORICAL FEATURE ANALYSIS
        # ==============================================================

        else:

            counts = (
                active_df[selected_feature]
                .value_counts()
                .reset_index()
            )

            counts.columns = [
                selected_feature,
                'count'
            ]

            c1, c2 = st.columns(2)

            with c1:

                fig_bar = px.bar(
                    counts,
                    x=selected_feature,
                    y='count',
                    color='count',
                    title=f"{selected_feature} Frequency"
                )

                st.plotly_chart(
                    fig_bar,
                    width="stretch"
                )

            with c2:

                fig_pie = px.pie(
                    counts,
                    names=selected_feature,
                    values='count',
                    title=f"{selected_feature} Composition"
                )

                st.plotly_chart(
                    fig_pie,
                    width="stretch"
                )

        if target_col and selected_feature != target_col:
            st.markdown("#### Default rate by selected feature")
            risk_df = analysis_df[[selected_feature, target_col]].dropna().copy()

            if risk_df.empty:
                st.info("No non-missing values are available for this comparison.")
            else:
                if selected_feature in numeric_features:
                    unique_count = risk_df[selected_feature].nunique()
                    if unique_count > 1:
                        risk_df["Feature group"] = pd.qcut(
                            risk_df[selected_feature],
                            q=min(10, unique_count),
                            duplicates="drop",
                        ).astype(str)
                    else:
                        risk_df["Feature group"] = risk_df[selected_feature].astype(str)
                else:
                    risk_df["Feature group"] = risk_df[selected_feature].astype(str)

                risk_summary = (
                    risk_df.groupby("Feature group", observed=False)[target_col]
                    .agg(default_rate="mean", applicants="count")
                    .reset_index()
                )
                risk_summary["default_rate"] *= 100
                fig_risk = px.bar(
                    risk_summary,
                    x="Feature group",
                    y="default_rate",
                    hover_data=["applicants"],
                    labels={"default_rate": "Default rate (%)"},
                    title=f"Observed default rate across {selected_feature}",
                )
                st.plotly_chart(fig_risk, width="stretch")

                if risk_df[target_col].nunique() == 2:
                    woe_table, information_value = calculate_woe_iv(
                        risk_df,
                        selected_feature,
                        target_col,
                    )
                    st.markdown("#### WoE and Information Value (EDA diagnostic)")
                    st.caption(
                        "Numeric features are grouped into quantile bins; 0.5-count "
                        "smoothing keeps empty class cells finite. This descriptive "
                        "analysis is not used to fit or encode the logistic model."
                    )
                    st.metric("Information Value", f"{information_value:.4f}")
                    st.dataframe(
                        woe_table.style.format(
                            {
                                "Default rate": "{:.1%}",
                                "WoE (non-default / default)": "{:.3f}",
                                "IV contribution": "{:.4f}",
                            }
                        ),
                        width="stretch",
                    )
                else:
                    st.info(
                        "WoE/IV requires both defaults and non-defaults. "
                        "Select All applicants to compare the classes."
                    )
    # ==========================================================================
    # TAB 3 — BIVARIATE ANALYSIS
    # ==========================================================================

    with tab_bi:

        st.subheader(
            "Feature Interaction & Relationship Analysis"
        )

        st.markdown("""
        This section dynamically adapts to:
        - Numerical vs Numerical
        - Numerical vs Categorical
        - Categorical vs Categorical
        """)

        # ==============================================================
        # VARIABLE SELECTION
        # ==============================================================

        col1, col2 = st.columns(2)

        with col1:

            x_var = st.selectbox(
                "Select First Variable",
                all_features,
                key="x_bi"
            )

        with col2:

            y_var = st.selectbox(
                "Select Second Variable",
                all_features,
                index=min(1, len(all_features)-1),
                key="y_bi"
            )

        # ==============================================================
        # PREVENT SAME VARIABLE COMPARISON
        # ==============================================================

        if x_var == y_var:

            st.warning(
                "Please select two different variables."
            )

        else:

            # ==========================================================
            # VARIABLE TYPE DETECTION
            # ==============================================================

            x_is_num = x_var in numeric_features
            y_is_num = y_var in numeric_features

            # ==========================================================
            # CASE 1 — NUMERIC VS NUMERIC
            # ==============================================================

            if x_is_num and y_is_num:

                st.markdown(
                    f"## Numerical Relationship: `{x_var}` vs `{y_var}`"
                )

                fig_reg, ax_reg = plt.subplots(
                    figsize=(10, 5)
                )

                sns.regplot(
                    data=active_df,
                    x=x_var,
                    y=y_var,
                    scatter_kws={"alpha": 0.4},
                    line_kws={"color": "red"},
                    ax=ax_reg
                )

                ax_reg.set_title(
                    f"Regression Trend Between {x_var} and {y_var}"
                )

                st.pyplot(fig_reg)

                plt.close(fig_reg)

                fig_scatter = px.scatter(
                    active_df,
                    x=x_var,
                    y=y_var,
                    color=target_col
                    if target_col not in [x_var, y_var]
                    else None,
                    title=f"{x_var} vs {y_var}"
                )

                st.plotly_chart(
                    fig_scatter,
                    width="stretch"
                )

                fig_density = px.density_heatmap(
                    active_df,
                    x=x_var,
                    y=y_var,
                    title=f"Density Heatmap of {x_var} and {y_var}"
                )

                st.plotly_chart(
                    fig_density,
                    width="stretch"
                )

                corr_val = (
                    active_df[[x_var, y_var]]
                    .corr()
                    .iloc[0, 1]
                )

                st.metric(
                    "Pearson Correlation Coefficient",
                    f"{corr_val:.4f}"
                )

            # ==========================================================
            # CASE 2 — NUMERIC VS CATEGORICAL
            # ==============================================================

            elif (
                (x_is_num and not y_is_num)
                or
                (not x_is_num and y_is_num)
            ):

                # ======================================================
                # DETERMINE TRUE NUMERIC & TRUE CATEGORICAL VARIABLE
                # ==============================================================

                if x_is_num:

                    numeric_var = x_var
                    categorical_var = y_var

                else:

                    numeric_var = y_var
                    categorical_var = x_var

                st.markdown(
                    f"## Distribution of `{numeric_var}` Across `{categorical_var}` Groups"
                )

                # ======================================================
                # BOXPLOT
                # ==============================================================

                fig_box = px.box(
                    active_df,
                    x=categorical_var,
                    y=numeric_var,
                    color=categorical_var,
                    title=f"{numeric_var} Distribution by {categorical_var}"
                )

                st.plotly_chart(
                    fig_box,
                    width="stretch"
                )

                # ======================================================
                # VIOLIN PLOT
                # ==============================================================

                fig_violin = px.violin(
                    active_df,
                    x=categorical_var,
                    y=numeric_var,
                    color=categorical_var,
                    box=True,
                    title=f"Violin Density Distribution of {numeric_var}"
                )

                st.plotly_chart(
                    fig_violin,
                    width="stretch"
                )

                # ======================================================
                # CATEGORY MEAN COMPARISON
                # ==============================================================

                grouped_means = (

                    active_df
                    .groupby(categorical_var)[numeric_var]
                    .mean()
                    .reset_index()
                    .sort_values(
                        by=numeric_var,
                        ascending=False
                    )
                )

                fig_mean = px.bar(
                    grouped_means,
                    x=categorical_var,
                    y=numeric_var,
                    color=numeric_var,
                    title=f"Average {numeric_var} by {categorical_var}"
                )

                st.plotly_chart(
                    fig_mean,
                    width="stretch"
                )

                # ======================================================
                # HISTOGRAM OVERLAY
                # ==============================================================

                fig_hist = px.histogram(
                    active_df,
                    x=numeric_var,
                    color=categorical_var,
                    nbins=30,
                    opacity=0.6,
                    barmode='overlay',
                    title=f"{numeric_var} Distribution Across {categorical_var}"
                )

                st.plotly_chart(
                    fig_hist,
                    width="stretch"
                )

                # ======================================================
                # KDE DISTRIBUTION COMPARISON
                # ==============================================================

                fig_kde, ax_kde = plt.subplots(
                    figsize=(10, 5)
                )

                sns.kdeplot(
                    data=active_df,
                    x=numeric_var,
                    hue=categorical_var,
                    fill=True,
                    common_norm=False,
                    alpha=0.3,
                    ax=ax_kde
                )

                ax_kde.set_title(
                    f"KDE Density of {numeric_var} Across {categorical_var}"
                )

                st.pyplot(fig_kde)

                plt.close(fig_kde)

                # ======================================================
                # STRIP PLOT
                # ==============================================================

                fig_strip, ax_strip = plt.subplots(
                    figsize=(10, 5)
                )

                sns.stripplot(
                    data=active_df,
                    x=categorical_var,
                    y=numeric_var,
                    alpha=0.4,
                    ax=ax_strip
                )

                ax_strip.set_title(
                    f"Raw Observation Spread of {numeric_var}"
                )

                st.pyplot(fig_strip)

                plt.close(fig_strip)

                # ======================================================
                # GROUPED SUMMARY TABLE
                # ==============================================================

                st.markdown(
                    f"### Summary Statistics: `{numeric_var}` grouped by `{categorical_var}`"
                )

                grouped_stats = (

                    active_df
                    .groupby(categorical_var)[numeric_var]
                    .describe()
                    .round(2)
                )

                st.dataframe(
                    grouped_stats,
                    width="stretch"
                )

            # ==========================================================
            # CASE 3 — CATEGORICAL VS CATEGORICAL
            # ==============================================================

            else:

                st.markdown(
                    f"## Categorical Relationship: `{x_var}` vs `{y_var}`"
                )

                crosstab = pd.crosstab(
                    active_df[x_var],
                    active_df[y_var]
                )

                fig_heat, ax_heat = plt.subplots(
                    figsize=(10, 5)
                )

                sns.heatmap(
                    crosstab,
                    annot=True,
                    fmt='d',
                    cmap='Blues',
                    ax=ax_heat
                )

                ax_heat.set_title(
                    f"{x_var} vs {y_var} Heatmap"
                )

                st.pyplot(fig_heat)

                plt.close(fig_heat)

                crosstab_norm = pd.crosstab(
                    active_df[x_var],
                    active_df[y_var],
                    normalize='index'
                ).reset_index()

                crosstab_melt = crosstab_norm.melt(
                    id_vars=x_var
                )

                fig_stack = px.bar(
                    crosstab_melt,
                    x=x_var,
                    y='value',
                    color=y_var,
                    title=f"{y_var} Composition Within {x_var}"
                )

                st.plotly_chart(
                    fig_stack,
                    width="stretch"
                )

    # ==========================================================================
    # GLOBAL CORRELATION MATRIX
    # ==========================================================================

    st.markdown("---")

    st.subheader(
        "Global Numerical Correlation Matrix"
    )

    corr_matrix = (
        active_df[numeric_features]
        .corr()
    )

    fig_corr = px.imshow(
        corr_matrix,
        text_auto=".2f",
        color_continuous_scale='RdBu_r',
        title="Numerical Feature Correlation Heatmap"
    )

    st.plotly_chart(
        fig_corr,
        width="stretch"
    )
elif page == "3. Model Evaluation (Task 2)":
    st.title("Credit Risk Model Evaluation & Challenger Diagnostics")
    st.markdown("""
    This assessment suite evaluates the fitted Logistic Regression pipeline on the
    held-out test data. Adjust the cutoff to explore the trade-off between catching
    defaults and incorrectly flagging non-default applicants.
    """)
    st.markdown("---")

    try:
        # 1. Score held-out rows through the complete fitted sklearn pipeline.
        test_df = deduplicate_applicants(df_test)
        target_col = "default_flag"
        
        if target_col not in test_df.columns:
            st.error(f"Target column '{target_col}' missing from your test.csv file framework.")
        else:
            y_eval = test_df[target_col].astype(int).to_numpy()
            X_eval = test_df.drop(columns=[target_col])
            probs = model.predict_proba(X_eval)[:, 1]
            
            # The cutoff changes binary decisions; the fitted model and its
            # probabilities remain fixed while the user explores trade-offs.
            threshold = st.slider(
                "Default-risk decision threshold",
                min_value=0.01,
                max_value=0.99,
                value=0.35,
                step=0.01,
                help="Applicants at or above this predicted default probability are flagged as defaults.",
            )
            preds = (probs >= threshold).astype(int)
            eval_auc = roc_auc_score(y_eval, probs)
            gini_coeff = (2 * eval_auc) - 1
            acc = accuracy_score(y_eval, preds)
            prec = precision_score(y_eval, preds, zero_division=0)
            rec = recall_score(y_eval, preds, zero_division=0)
            f1 = f1_score(y_eval, preds, zero_division=0)
            cm = confusion_matrix(y_eval, preds, labels=[0, 1])
            tn, fp, fn, tp = cm.ravel()
            
            from sklearn.metrics import roc_curve, precision_recall_curve

            # ==========================================
            # Info on the link of credit score with threshold
            # ==========================================
            st.subheader("Decision Threshold & Model Performance")
            
            st.info(
                f"At a **{threshold:.2f}** cutoff, applicants with a predicted default "
                "probability at or above the cutoff are flagged. Adjust the slider to "
                "see how the operating point and classification metrics respond. "
                "AUC and Gini describe ranking quality and do not change with the cutoff."
            )
            
            col1, col2, col3 = st.columns(3)
            col1.metric(label="Core Logistic Regression AUC", value=f"{eval_auc:.4f}")
            col2.metric(label="Gini Coefficient", value=f"{gini_coeff:.4f}")
            col3.metric(label="Target Baseline Requirement", value="0.6800", delta=f"{eval_auc - 0.6800:.4f}")
            
            # Performance Metrics Expander Table
            with st.expander(f"Metrics at selected threshold ({threshold:.2f})", expanded=True):
                m_col1, m_col2, m_col3, m_col4 = st.columns(4)
                m_col1.metric("Model Accuracy", f"{acc:.2%}")
                m_col2.metric("Precision (Class 1 Defaults)", f"{prec:.2%}")
                m_col3.metric("Recall / Sensitivity", f"{rec:.2%}")
                m_col4.metric("F1-Score", f"{f1:.4f}")
                st.metric(
                    "Applicants flagged",
                    f"{int(preds.sum()):,}",
                    f"{preds.mean():.1%} of test rows",
                )
                st.caption(
                    f"At this cutoff, {tp:,} defaults are flagged correctly and "
                    f"{fn:,} defaults are missed; {fp:,} non-defaults are flagged."
                )

            approved = probs < threshold
            approval_rate = float(approved.mean())
            approved_default_rate = (
                float(y_eval[approved].mean()) if approved.any() else 0.0
            )
            policy_col1, policy_col2 = st.columns(2)
            policy_col1.metric(
                "Applicants approved",
                f"{int(approved.sum()):,}",
                f"{approval_rate:.1%} of test applicants",
            )
            policy_col2.metric(
                "Observed default rate among approvals",
                f"{approved_default_rate:.2%}",
            )

            policy_rows = []
            for cutoff in np.linspace(0.01, 0.99, 99):
                cutoff_approved = probs < cutoff
                policy_rows.append(
                    {
                        "Approval rate": float(cutoff_approved.mean()),
                        "Observed default rate": (
                            float(y_eval[cutoff_approved].mean())
                            if cutoff_approved.any()
                            else np.nan
                        ),
                        "Cutoff": cutoff,
                    }
                )
            policy_curve = pd.DataFrame(policy_rows)
            st.subheader("Approval volume vs. observed portfolio risk")
            st.caption(
                "Applicants below the cutoff are treated as approved. This curve "
                "shows the test-set default rate among that group; it is not a "
                "profitability estimate or an approval recommendation."
            )
            fig_policy = go.Figure()
            fig_policy.add_trace(
                go.Scatter(
                    x=policy_curve["Approval rate"],
                    y=policy_curve["Observed default rate"],
                    customdata=policy_curve["Cutoff"],
                    mode="lines",
                    line={"color": "#245B75", "width": 3},
                    name="Test-set policy curve",
                    hovertemplate=(
                        "Approval rate: %{x:.1%}<br>"
                        "Default rate among approvals: %{y:.1%}<br>"
                        "Cutoff: %{customdata:.2f}<extra></extra>"
                    ),
                )
            )
            fig_policy.add_trace(
                go.Scatter(
                    x=[approval_rate],
                    y=[approved_default_rate],
                    mode="markers",
                    marker={"color": "#E58A2B", "size": 12},
                    name=f"Selected cutoff: {threshold:.2f}",
                    hovertemplate=(
                        "Selected cutoff<br>Approval rate: %{x:.1%}<br>"
                        "Default rate: %{y:.1%}<extra></extra>"
                    ),
                )
            )
            fig_policy.update_layout(
                xaxis_title="Applicants approved (% of test set)",
                yaxis_title="Observed default rate among approved applicants",
                xaxis_tickformat=".0%",
                yaxis_tickformat=".0%",
                legend={"orientation": "h", "y": 1.12},
                margin={"t": 30, "b": 30},
            )
            st.plotly_chart(fig_policy, width="stretch")

            st.markdown("---")

            # ==========================================
            # PILLAR 2: SCORECARD VISUAL DIAGNOSTICS
            # ==========================================
            st.subheader("Core Scorecard Visual Diagnostics")
            chart_col1, chart_col2 = st.columns(2)

            with chart_col1:
                st.markdown("**Receiver Operating Characteristic (ROC) Curve**")
                fpr_log, tpr_log, _ = roc_curve(y_eval, probs)
                
                fig_roc, ax_roc = plt.subplots(figsize=(6, 5))
                ax_roc.plot(fpr_log, tpr_log, label=f"Logistic Regression (AUC = {eval_auc:.4f})", color="darkorange", lw=2)
                ax_roc.plot([0, 1], [0, 1], color="navy", lw=1, linestyle="--")
                
                false_positive_rate = fp / (fp + tn) if (fp + tn) else 0
                ax_roc.plot(false_positive_rate, rec, 'ro', markersize=8, label=f'Threshold ({threshold:.2f})')
                ax_roc.set_xlim([0.0, 1.0])
                ax_roc.set_ylim([0.0, 1.05])
                ax_roc.set_xlabel("False Positive Rate")
                ax_roc.set_ylabel("True Positive Rate")
                ax_roc.legend(loc="lower right")
                ax_roc.grid(True, linestyle=":", alpha=0.6)
                st.pyplot(fig_roc)

            with chart_col2:
                st.markdown("**Confusion Matrix Heatmap (Class 1 Focus)**")
                fig_cm, ax_cm = plt.subplots(figsize=(6, 5))
                cax = ax_cm.matshow(cm, cmap=plt.cm.Oranges, alpha=0.7)
                fig_cm.colorbar(cax)
                
                for i in range(cm.shape[0]):
                    for j in range(cm.shape[1]):
                        ax_cm.text(x=j, y=i, s=f"{cm[i, j]:,}", va='center', ha='center', size='large', weight='bold')
                
                ax_cm.set_xticks([0, 1])
                ax_cm.set_yticks([0, 1])
                ax_cm.set_xticklabels(['Predicted Good (0)', 'Predicted Default (1)'])
                ax_cm.set_yticklabels(['Actual Good (0)', 'Actual Default (1)'])
                ax_cm.set_xlabel('Predicted Outcomes')
                ax_cm.set_ylabel('Actual Outcomes')
                st.pyplot(fig_cm)

            st.markdown("---")

            # ==========================================
            # PILLAR 3: CHALLENGER MODEL COMPARISON(with lightGBM)
            # ==========================================
            st.subheader("Challenger Model Comparison Playground")
            st.markdown("""
            Evaluating our explainable Logistic Regression scorecard against an advanced non-linear **LightGBM Classifier** to quantify performance limits on imbalanced default targets.
            """)
            
            try:
                st.info("Challenger predictions are cached while you adjust the decision threshold.")
                
                # The challenger uses the same fitted feature transforms as the
                # logistic model, learned exclusively from the training set.
                train_df = pd.read_csv("train.csv")
                y_train = train_df[target_col].astype(int).to_numpy()
                X_train = train_df.drop(columns=[target_col])
                lgbm_probs = fit_challenger_predict(
                    X_train,
                    y_train,
                    X_eval,
                    joblib.hash(model),
                    model,
                )
                
                lgbm_auc = roc_auc_score(y_eval, lgbm_probs)
                fpr_lgbm, tpr_lgbm, _ = roc_curve(y_eval, lgbm_probs)
                
                # Side-by-Side Model Graph Comparisons
                comp_col1, comp_col2 = st.columns(2)
                
                with comp_col1:
                    st.markdown("**ROC Curves Comparison**")
                    fig_comp1, ax_comp1 = plt.subplots(figsize=(6, 5))
                    ax_comp1.plot(fpr_log, tpr_log, label=f"Logistic Regression (AUC = {eval_auc:.4f})", lw=2)
                    ax_comp1.plot(fpr_lgbm, tpr_lgbm, label=f"LightGBM Challenger (AUC = {lgbm_auc:.4f})", lw=2, color='purple')
                    ax_comp1.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--")
                    ax_comp1.set_xlabel("False Positive Rate")
                    ax_comp1.set_ylabel("True Positive Rate")
                    ax_comp1.legend(loc="lower right")
                    ax_comp1.grid(True, linestyle=":", alpha=0.6)
                    st.pyplot(fig_comp1)
                    
                with comp_col2:
                    st.markdown("**Precision-Recall Curves (Class 1 Focus)**")
                    log_p, log_r, _ = precision_recall_curve(y_eval, probs)
                    lgbm_p, lgbm_r, _ = precision_recall_curve(y_eval, lgbm_probs)
                    
                    fig_comp2, ax_comp2 = plt.subplots(figsize=(6, 5))
                    ax_comp2.plot(log_r, log_p, label=f"Logistic Regression", lw=2)
                    ax_comp2.plot(lgbm_r, lgbm_p, label=f"LightGBM", lw=2, color='purple')
                    ax_comp2.set_xlabel("Recall (Catching Defaults)")
                    ax_comp2.set_ylabel("Precision (Accuracy of Flags)")
                    ax_comp2.legend(loc="lower left")
                    ax_comp2.grid(True, linestyle=":", alpha=0.6)
                    st.pyplot(fig_comp2)
                
            except ImportError as challenger_error:
                st.info(
                    "The optional LightGBM challenger is unavailable in this "
                    f"environment; logistic-regression results are unaffected. ({challenger_error})"
                )

            st.markdown("---")

            # ==========================================
            # PILLAR 4: RISK SEPARATION PROFILE
            # ==========================================
            st.subheader("Probability Separation Profile (Good vs. Bad)")
            st.markdown("Tracks how effectively the scorecard assigns higher default probabilities to actual defaults compared to non-defaulting accounts.")
            
            fig_sep, ax_sep = plt.subplots(figsize=(10, 4))
            ax_sep.hist(probs[y_eval == 0], bins=40, alpha=0.6, label='Actual Non-Defaults (Good Borrowers)', color='g', density=True)
            ax_sep.hist(probs[y_eval == 1], bins=40, alpha=0.6, label='Actual Defaults (Bad Borrowers)', color='r', density=True)
            
            # Plot vertical line matching our tight threshold cutoff
            ax_sep.axvline(threshold, color='blue', linestyle='--', lw=2, label=f'Cutoff ({threshold:.2f})')
            ax_sep.set_xlabel('Predicted Probability of Default')
            ax_sep.set_ylabel('Density Frequency')
            ax_sep.legend(loc='upper right')
            ax_sep.grid(True, linestyle=":", alpha=0.5)
            st.pyplot(fig_sep)

    except FileNotFoundError as e:
        st.error(f"Required model files missing from the working directory. Make sure you run your training script first. Details: {e}")
    except KeyError as e:
        st.error(f"Pipeline mapping key mismatch error: {e}. Please clear Streamlit cache and restart.")