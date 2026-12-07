# Credit Risk Model

This project uses the **FNB DataQuest 2026 dataset**. The source CSV data is
not included in this repository; place the authorized `train.csv` and
`test.csv` files in the project directory locally to run the app and reproduce
the analysis. These files are excluded by `.gitignore`.

## Run the application

Use Python 3.10 or later. From the project directory, create and activate a
virtual environment, install the packages, then start Streamlit:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

Refresh the presentation after training:

```powershell
python build_report.py
```

`lightgbm` is optional and is used only for the challenger-model comparison:

```powershell
python -m pip install lightgbm
```

## Model training and evaluation

`train_model.py` removes rows without a target, keeps one row per applicant,
and rejects applicant IDs with conflicting labels. It evaluates a
scikit-learn `Pipeline` on a stratified holdout split, then fits the final
pipeline on all unique training applicants and saves it to `model.pkl`.
Imputation, missingness indicators, scaling, and category encoding are learned
inside the pipeline from each training partition. One-hot categories use a dropped reference category to avoid
redundant indicator columns. Income, loan amount, and revolving balance receive
`log1p` transforms; delinquency-recency missingness
is preserved as unknown, not interpreted as "never delinquent." Derived
affordability and debt-stress features are target-independent. The training
workflow exports fitted coefficients to `final_model_coefficients.csv` and
reports AUC on the separate, deduplicated `test.csv`.

The model-evaluation page scores one row per applicant in `test.csv` with the
saved pipeline. Its threshold slider adjusts the classification cutoff and
refreshes threshold-dependent metrics, flagged volume, approval rate, and the
observed default rate among approvals; it does not retrain the model.
Legacy model artifacts are retrained automatically when they are not a
compatible fitted scikit-learn pipeline.

The EDA page reports raw missingness and applicant-level data quality, supports
filtering by default outcome, and shows distributions, bivariate relationships,
observed default rates, and a univariate IV ranking. Chart sampling affects
visuals only: missingness, default-rate summaries, and WoE/IV use the complete
selected cohort. Smoothed WoE/IV are descriptive EDA summaries only; they are
not used as supervised encodings or automatic feature selection in model
fitting.

## Data understanding and limitations

- `train.csv` has 84,683 rows and 84,013 distinct applicant IDs; `test.csv` has
  36,277 rows and 35,987 distinct IDs. There are 409 exact duplicate training
  rows and 193 exact duplicate test rows. Train/test have no shared applicant
  IDs and no conflicting labels within repeated IDs.
- Repeated IDs are not all identical: 261 training IDs and 97 test IDs have
  different loan amounts across their repeated records. The current workflow
  deliberately evaluates one row per applicant and retains the first record.
  Treat this as an applicant-level simplification; confirm the true row grain
  before using the data as separate loan applications.
- `loan_book.csv` is an exact row-multiset copy of the supplied train and test
  splits combined. It is not a third independent sample or validation set.
- The target default rate is `15.46%` among unique training applicants.
  Delinquency-recency missingness is `49.95%`; income `7.15%`, employment
  length `3.11%`, and open-account count `2.02%`. Missing delinquency recency
  is retained as unknown and median-imputed only within each fitted training
  partition, with a missingness indicator.
- Only `14.5%` of unambiguous ISO-formatted application dates agree with the
  supplied weekday label. Both date fields are therefore excluded from model
  inputs. EDA keeps the source fields visible as a data-quality finding.
- Default rates rise across higher DTI bins and lower income/younger age bins
  in this simulated sample. These are descriptive associations, not causal
  effects; age, region, housing, and digital-access variables need proxy and
  fairness review before any real-world use.

The current reproducible run produced a stratified holdout AUC of `0.7928` and
a deduplicated external test AUC of `0.7961`. At a `0.35` cutoff, test accuracy
was `84.92%`, precision `51.37%`, recall `37.49%`, and F1 `0.4335`
(`4,041` applicants flagged). These
threshold metrics describe one operating point, not a recommended lending
policy or a profitability estimate.

`build_report.py` refreshes the improved deck from the fitted model and current
data, using the original competition cover image and updating performance
figures, EDA counts, the logistic-model form, and coefficient highlights.
