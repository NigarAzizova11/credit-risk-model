"""Loading and light cleaning for the German Credit dataset.

The original UCI column names are very long (e.g.
'status_of_existing_checking_account'), so I rename them to something
shorter that doesn't make the plots unreadable.
"""

import pandas as pd

RENAME = {
    "status_of_existing_checking_account": "checking_status",
    "duration_in_month": "duration_months",
    "credit_history": "credit_history",
    "purpose": "purpose",
    "credit_amount": "credit_amount",
    "savings_account_and_bonds": "savings",
    "present_employment_since": "employment_since",
    "installment_rate_in_percentage_of_disposable_income": "installment_rate",
    "personal_status_and_sex": "personal_status",
    "other_debtors_or_guarantors": "other_debtors",
    "present_residence_since": "residence_since",
    "property": "property",
    "age_in_years": "age",
    "other_installment_plans": "other_plans",
    "housing": "housing",
    "number_of_existing_credits_at_this_bank": "existing_credits",
    "job": "job",
    "number_of_people_being_liable_to_provide_maintenance_for": "num_dependents",
    "telephone": "telephone",
    "foreign_worker": "foreign_worker",
    "creditability": "target",
}

NUMERIC = ["duration_months", "credit_amount", "installment_rate",
           "residence_since", "age", "existing_credits", "num_dependents"]


def prepare(df):
    """Renaming + label cleanup. Works with or without the target column,
    so predict.py can reuse it for new applications."""
    df = df.rename(columns=RENAME)

    if "target" in df.columns:
        # bad = 1, because "bad credit" is the event we want to catch
        df["target"] = (df["target"] == "bad").astype(int)

    # the text labels have some noise like leading "... <" from the codebook
    for col in df.select_dtypes("object").columns:
        df[col] = df[col].str.strip().str.replace("... ", "", regex=False)

    return df


def load_data(path="data/germancredit.csv"):
    return prepare(pd.read_csv(path))


def get_feature_types(df):
    categorical = [c for c in df.columns if c not in NUMERIC + ["target"]]
    return NUMERIC, categorical


if __name__ == "__main__":
    df = load_data()
    print(df.shape)
    print(df["target"].value_counts(normalize=True).round(3))
