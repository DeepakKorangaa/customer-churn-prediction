from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler
)

from threadpoolctl import threadpool_limits


# Project paths

ROOT = Path(__file__).resolve().parent

DATA = ROOT / "data" / "customer_churn.csv"

MODEL = ROOT / "models" / "churn.joblib"

REPORTS = ROOT / "reports"


URL = (
    "https://raw.githubusercontent.com/IBM/"
    "telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)


# Numerical columns

NUM = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]


# Additional services

ADDONS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies"
]


YN = ["No", "Yes"]


# Categorical columns

CAT = {
    "gender": ["Female", "Male"],

    "Partner": YN,

    "Dependents": YN,

    "PhoneService": ["Yes", "No"],

    "MultipleLines": YN + ["No phone service"],

    "InternetService": [
        "Fiber optic",
        "DSL",
        "No"
    ],

    **{
        c: YN + ["No internet service"]
        for c in ADDONS
    },

    "Contract": [
        "Month-to-month",
        "One year",
        "Two year"
    ],

    "PaperlessBilling": ["Yes", "No"],

    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
}


COLS = NUM + list(CAT)


# Load dataset and split

def load_split():

    if not DATA.exists():

        DATA.parent.mkdir(exist_ok=True)

        pd.read_csv(URL).to_csv(
            DATA,
            index=False
        )

    df = pd.read_csv(DATA)

    if (
        df.customerID.isna().any()
        or df.customerID.duplicated().any()
    ):
        raise ValueError(
            "Customer IDs must be present and unique."
        )

    X = df[COLS]

    y = df["Churn"].str.strip().map({
        "No": 0,
        "Yes": 1
    })

    if y.isna().any() or y.nunique() != 2:

        raise ValueError(
            "Churn must contain both Yes and No."
        )

    return train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )


# Feature engineering

def features(df):

    missing = sorted(
        set(COLS) - set(df.columns)
    )

    if missing:

        raise ValueError(
            "Missing columns: " + ", ".join(missing)
        )

    X = df[COLS].copy()

    for c in NUM:

        raw = (
            X[c]
            .astype("string")
            .str.strip()
            .replace("", pd.NA)
        )

        X[c] = pd.to_numeric(
            raw,
            errors="raise"
        ).astype(float)

        if c != "TotalCharges" and X[c].isna().any():

            raise ValueError(
                f"{c} cannot be blank"
            )

        if (X[c] < 0).any() or np.isinf(X[c]).any():

            raise ValueError(
                f"Invalid number in {c}"
            )

    if (
        not X.SeniorCitizen.isin([0, 1]).all()
        or (X.tenure % 1 != 0).any()
    ):

        raise ValueError(
            "Use 0 or 1 for SeniorCitizen "
            "and whole months for tenure."
        )

    for c, allowed in CAT.items():

        X[c] = X[c].astype(str).str.strip()

        if not X[c].isin(allowed).all():

            raise ValueError(
                f"{c} must be one of {allowed}"
            )

    # New feature 1

    X["AverageMonthlySpend"] = (
        X.TotalCharges /
        X.tenure.replace(0, np.nan)
    )

    # New feature 2

    X["TotalAddOns"] = (
        X[ADDONS]
        .eq("Yes")
        .sum(axis=1)
    )

    return X


# Machine learning pipeline

def build_model(classifier):

    numeric = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler()
    )

    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    )

    preprocess = ColumnTransformer([

        (
            "numbers",
            numeric,
            NUM + [
                "AverageMonthlySpend",
                "TotalAddOns"
            ]
        ),

        (
            "categories",
            encoder,
            list(CAT)
        )

    ])

    return make_pipeline(
        FunctionTransformer(features),
        preprocess,
        classifier
    )


# Customer prediction

def predict(bundle, df):

    with threadpool_limits(limits=1):

        p = bundle["model"].predict_proba(df)[:, 1]

    result = pd.DataFrame({
        "row": range(1, len(df) + 1)
    })

    result["churn_probability"] = p

    result["predicted_churn"] = np.where(
        p >= bundle["threshold"],
        "Yes",
        "No"
    )

    return result