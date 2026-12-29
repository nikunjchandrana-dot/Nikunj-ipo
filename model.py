"""Chronological, user-data-trained IPO listing-return XGBoost benchmark."""
from __future__ import annotations
import io
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

FEATURES = ["Issue_Price", "Issue_Size_Cr", "QIB_Subscription", "NII_Subscription", "Retail_Subscription", "Total_Subscription"]
REQUIRED = ["IPO_Name", "Listing_Date", *FEATURES, "Listing_Price"]

@dataclass
class TrainedModel:
    estimator: XGBRegressor
    metrics: dict
    residual_percentiles: tuple[float, float]
    holdout: pd.DataFrame


def training_template() -> bytes:
    return (",".join(REQUIRED) + "\n").encode("utf-8")


def prepare_history(csv_data: bytes, today: str = "2026-12-29") -> tuple[pd.DataFrame, dict]:
    try:
        df = pd.read_csv(io.BytesIO(csv_data))
    except Exception as exc:
        raise ValueError(f"Could not read CSV: {exc}") from exc
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError("Missing CSV columns: " + ", ".join(missing))
    initial = len(df)
    df = df[REQUIRED].copy()
    # ISO YYYY-MM-DD dates are required to avoid regional day/month ambiguity.
    if not df["Listing_Date"].dropna().astype(str).str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
        raise ValueError("Use YYYY-MM-DD format in Listing_Date.")
    df["Listing_Date"] = pd.to_datetime(df["Listing_Date"], format="%Y-%m-%d", errors="coerce")
    for col in FEATURES + ["Listing_Price"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=REQUIRED)
    df = df[(df["Listing_Date"] <= pd.Timestamp(today)) &
            (df["Listing_Price"] > 0) & (df["Issue_Price"] > 0) &
            (df["Issue_Size_Cr"] > 0)]
    for c in FEATURES[2:]:
        df = df[df[c] >= 0]
    df = df.drop_duplicates(subset=["IPO_Name", "Listing_Date"], keep="first")
    df = df.sort_values(["Listing_Date", "IPO_Name"]).reset_index(drop=True)
    if len(df) < 60:
        raise ValueError(f"At least 60 valid, completed IPOs are required; found {len(df)} of {initial} CSV rows.")
    df["Listing_Gain_Pct"] = 100 * (df["Listing_Price"] / df["Issue_Price"] - 1)
    return df, {"original": initial, "valid": len(df), "dropped": initial - len(df)}


def train(csv_data: bytes, today: str = "2026-12-29") -> TrainedModel:
    df, counts = prepare_history(csv_data, today)
    # Split by date with a non-overlapping listing-date boundary.
    tentative = int(len(df) * 0.8)
    cutoff = df.loc[tentative, "Listing_Date"]
    training = df[df["Listing_Date"] < cutoff]
    testing = df[df["Listing_Date"] >= cutoff]
    if len(training) < 40 or len(testing) < 12:
        raise ValueError("Need at least 40 earlier IPOs and 12 later IPOs on distinct dates for a holdout test.")
    params = dict(n_estimators=160, max_depth=2, learning_rate=0.045,
                  subsample=0.85, colsample_bytree=0.85, reg_lambda=5,
                  objective="reg:squarederror", random_state=42, n_jobs=2)
    model = XGBRegressor(**params)
    model.fit(training[FEATURES], training["Listing_Gain_Pct"])
    pred = model.predict(testing[FEATURES]).astype(float)
    actual = testing["Listing_Gain_Pct"].to_numpy(dtype=float)
    residuals = actual - pred
    baseline = float(training["Listing_Gain_Pct"].mean())
    holdout = testing[["IPO_Name", "Listing_Date", "Listing_Gain_Pct"]].copy()
    holdout["Predicted_Gain_Pct"] = pred
    holdout["Error_Pct_Points"] = actual - pred
    metrics = {
        **counts, "train_n": len(training), "test_n": len(testing),
        "train_end": training["Listing_Date"].max().strftime("%Y-%m-%d"),
        "test_start": testing["Listing_Date"].min().strftime("%Y-%m-%d"),
        "mae_pp": float(mean_absolute_error(actual, pred)),
        "rmse_pp": float(np.sqrt(mean_squared_error(actual, pred))),
        "baseline_mae_pp": float(mean_absolute_error(actual, np.full_like(actual, baseline))),
        "positive_precision": float(np.mean(actual[pred > 0] > 0)) if np.any(pred > 0) else None,
        "positive_predictions": int(np.sum(pred > 0)),
    }
    # Refit on all available completed historical records for future inference.
    final_model = XGBRegressor(**params)
    final_model.fit(df[FEATURES], df["Listing_Gain_Pct"])
    return TrainedModel(final_model, metrics, tuple(np.quantile(residuals, [0.10, 0.90])), holdout)


def predict(fitted: TrainedModel, inputs: dict) -> dict:
    row = {k: float(inputs[k]) for k in FEATURES}
    if row["Issue_Price"] <= 0 or row["Issue_Size_Cr"] <= 0 or any(row[k] < 0 for k in FEATURES[2:]):
        raise ValueError("Issue price and size must be positive; subscriptions cannot be negative.")
    estimated = float(fitted.estimator.predict(pd.DataFrame([row], columns=FEATURES))[0])
    low = estimated + fitted.residual_percentiles[0]
    high = estimated + fitted.residual_percentiles[1]
    return {"gain_pct": estimated, "listing_price": row["Issue_Price"] * (1 + estimated / 100),
            "historical_residual_range_pct": [low, high],
            "historical_residual_price": [row["Issue_Price"] * (1 + low / 100), row["Issue_Price"] * (1 + high / 100)]}


def screen_qib(qib: float, is_final: bool) -> str:
    if not is_final:
        return "In progress — final-day QIB demand is needed for classification"
    if qib >= 50:
        return "High QIB demand (≥50×) — fundamentals still require review"
    if qib >= 25:
        return "Moderate QIB demand (25–49.99×) — conditional review"
    if qib >= 10:
        return "Limited QIB demand (10–24.99×) — elevated caution"
    return "Low QIB demand (<10×) — elevated caution"


def fair_value(issue_price: float, eps: float, peer_pe: float) -> dict | None:
    if min(issue_price, eps, peer_pe) <= 0:
        return None
    price = eps * peer_pe
    # Sensitivity to the peer P/E assumption, not a probabilistic range.
    return {"base_price": price, "base_upside_pct": 100 * (price / issue_price - 1),
            "discount_20_price": price * 0.8, "premium_20_price": price * 1.2}
