import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data_files import NUMERIC

CATEGORIES = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
              "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
              "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
              "Contract", "PaperlessBilling", "PaymentMethod"]


def load_xy(path):
    frame = pd.read_csv(path)
    labels = frame["Churn"].map({"No": 0, "Yes": 1})
    if labels.isna().any() or labels.nunique() != 2:
        raise ValueError("Expected Yes and No in Churn")
    features = frame[[*NUMERIC, *CATEGORIES]].copy()
    for column in NUMERIC:
        features[column] = pd.to_numeric(features[column].replace(r"^\s*$", float("nan"), regex=True))
    return features, labels


def preprocessing():
    numeric = make_pipeline(SimpleImputer(strategy="constant", fill_value=0), StandardScaler())
    categorical = make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore"))
    return ColumnTransformer([("numeric", numeric, list(NUMERIC)), ("category", categorical, CATEGORIES)])
