import json
from datetime import datetime, timezone

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

import joblib
import pandas as pd

from src.data_files import ROOT

model = joblib.load(ROOT / "models/latest_model.joblib")
app = FastAPI(title="Customer Churn")


class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    gender: str
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: int = Field(ge=0)
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(customer: Customer):
    features = customer.model_dump()
    p = float(model.predict_proba(pd.DataFrame([features]))[0, 1])
    result = dict(churn_prediction=int(p >= .5), churn_probability=p, risk_label="high" if p >= .5 else "low")
    path = ROOT / "logs/predictions.jsonl"
    path.parent.mkdir(exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(dict(timestamp=datetime.now(timezone.utc).isoformat(), features=features, **result)) + "\n")
    return result
