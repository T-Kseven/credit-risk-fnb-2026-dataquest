# DataQuest 2026: Credit Risk Model

This is my FNB DataQuest 2026 project. I explored the simulated FNB DataQuest
loan-book data, built an interactive Streamlit EDA tool, and fitted a logistic
regression model to estimate default risk. The app also lets me see how a
different probability cutoff changes the number of applicants flagged. It is
a project and analysis tool, not an automatic loan-approval system.

The repository includes the simulated competition files `train.csv`,
`test.csv`, and `loan_book.csv`. They are synthetic DataQuest data, not real
FNB customer records. The project brief describes the dataset as simulated
and not specific to any country or region.

## Data files

- `train.csv` is the labelled training split used to fit and validate the
  model.
- `test.csv` is the labelled evaluation split used for the final test metrics
  and Streamlit threshold dashboard.
- `loan_book.csv` is supplied with the project data, but it is an exact
  row-multiset copy of `train.csv` and `test.csv` combined. It is not a third
  independent sample and is not used to fit the model.

## Run it

Use Python 3.10 or later. From the project folder, create a virtual
environment, install the requirements, train the model, and start Streamlit.
The three CSV files should remain in this folder alongside the scripts:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

After training, you can refresh the presentation with:

```powershell
python build_report.py
```

LightGBM is optional. It is used only for the challenger comparison in the
app; logistic regression remains the final model.

## How I fitted the model

`train_model.py` removes rows without a target and keeps one row per applicant.
It raises an error if repeated applicant IDs have conflicting labels. I use a
stratified 80/20 holdout to check performance, then refit the complete
scikit-learn pipeline on the unique training applicants and save it as
`model.pkl`.

The pipeline learns imputation, missing-value indicators, scaling, and
category encoding from its training data. This keeps those steps out of the
held-out split. The model uses target-independent ratios and `log1p`
transformations for financial variables. Missing delinquency recency stays
unknown; it is not treated as proof that an applicant was never delinquent.
The date and weekday fields are excluded because they do not agree reliably.
The fitted coefficients are saved to `final_model_coefficients.csv`.

The evaluation page scores the labelled `test.csv` file with the saved model.
Its slider changes the cutoff used to flag applicants; it does not retrain the
model or change its predicted probabilities. Accuracy, precision, recall, F1,
flagged volume, approval rate, and the observed default rate among approvals
change with the cutoff. AUC and Gini describe ranking across cutoffs.

## What I found in the data

- `train.csv` contains 84,683 rows and 84,013 distinct applicant IDs.
  `test.csv` contains 36,277 rows and 35,987 distinct IDs. There are 409 exact
  duplicate training rows and 193 exact duplicate test rows. No applicant IDs
  are shared between the two files, and repeated IDs have no conflicting
  labels.
- Some repeated IDs have different loan amounts: 261 in training and 97 in
  test. The current workflow keeps the first row for each applicant. I made
  this assumption visible because the correct row grain should be confirmed
  before treating these records as separate applications.
- `loan_book.csv` is an exact row-multiset copy of the train and test splits
  combined, so it is not a third independent sample.
- The default rate among unique training applicants is 15.46%. Delinquency
  recency is missing for 49.95% of applicants; income is missing for 7.15%,
  employment length for 3.11%, and open-account count for 2.02%. The model
  handles missing values inside the fitted pipeline.
- Only 14.5% of unambiguous ISO-formatted application dates agree with the
  supplied weekday label. I left both fields out of the model but kept the
  mismatch visible in the EDA.
- In this simulated sample, observed default rates rise across higher DTI bins
  and lower income/younger age bins. These are associations, not causes. Age,
  region, housing, and digital-access variables would need careful proxy and
  fairness review before any real-world use.

## Results and limitations

The latest run produced a holdout AUC of `0.7928` and a deduplicated test AUC
of `0.7961`. At a `0.35` cutoff, test accuracy was `84.92%`, precision was
`51.37%`, recall was `37.49%`, and F1 was `0.4335`; `4,041` applicants were
flagged. These numbers describe one cutoff, not a recommended lending policy
or a profitability estimate.

The EDA lets me filter by default outcome and compare distributions,
relationships, missingness, observed default rates, and WoE/IV. Charts can use
a reproducible sample to stay responsive; data-quality counts and WoE/IV use
the full selected group. WoE and IV are descriptive EDA summaries here, not
model encodings or automatic feature-selection rules.

The improved slide deck keeps the original FNB DataQuest competition cover
and credit-risk image. `build_report.py` refreshes its charts and metrics from
the included FNB DataQuest data and fitted model.

## AI use

I describe the AI tools I used, what they helped with, and what I checked in
[`AI_Usage_Reflection.txt`](./AI_Usage_Reflection.txt).
