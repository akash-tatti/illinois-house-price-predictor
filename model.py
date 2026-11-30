"""Data preparation and model training for the Cook County house price predictor.

Kept separate from the Streamlit UI so it can be tested and reused (see tests/).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path(__file__).parent / "data" / "cook_county_sales.csv"
RANDOM_STATE = 42
MIN_REGION_SALES = 150

NUMERIC_FEATURES = [
    "sqft", "lot_size", "bedrooms", "bathrooms", "house_age", "fireplaces",
    "garage_spaces", "has_central_air", "walk_score", "flood_zone",
    "latitude", "longitude", "is_chicago", "sale_month",
]
CATEGORICAL_FEATURES = ["region", "basement", "stories", "exterior"]


def _title(name: str) -> str:
    """'VILLAGE OF OAK PARK' -> 'Oak Park'."""
    name = re.sub(r"^(CITY|VILLAGE|TOWN) OF ", "", str(name).upper())
    return name.title()


def clean_sales(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn the raw Assessor extract (scripts/fetch_data.py) into a modeling table."""
    d = raw.copy()
    sale_date = pd.to_datetime(d["sale_date"])
    garage = d["char_gar1_size"].astype(str).str.extract(r"([\d.]+)")[0].astype(float)

    is_chicago = d["cook_municipality_name"].eq("CITY OF CHICAGO")
    region = np.where(
        is_chicago & d["chicago_community_area_name"].notna(),
        "Chicago: " + d["chicago_community_area_name"].astype(str).str.title(),
        d["cook_municipality_name"].map(_title),
    )

    out = pd.DataFrame({
        "pin": d["pin"].astype(str).str.zfill(14),
        "sale_date": sale_date.dt.date.astype(str),
        "price": d["sale_price"].astype(float),
        "sqft": d["char_bldg_sf"].astype(float),
        "lot_size": d["char_land_sf"].astype(float),
        "bedrooms": d["char_beds"].astype(float),
        "bathrooms": d["char_fbath"].astype(float) + 0.5 * d["char_hbath"].fillna(0).astype(float),
        "house_age": sale_date.dt.year - d["char_yrblt"].astype(float),
        "fireplaces": d["char_frpl"].fillna(0).astype(float),
        "garage_spaces": garage.fillna(0),
        "has_central_air": d["char_air"].eq("Central A/C").astype(int),
        "basement": d["char_bsmt"].fillna("Unknown"),
        "stories": d["char_type_resd"].fillna("Unknown"),
        "exterior": d["char_ext_wall"].fillna("Unknown"),
        "walk_score": d["access_cmap_walk_total_score"].astype(float),
        "flood_zone": d["env_flood_fema_sfha"].astype(str).str.lower().eq("true").astype(int),
        "latitude": d["lat"].astype(float),
        "longitude": d["lon"].astype(float),
        "is_chicago": is_chicago.astype(int),
        "region": region,
        "sale_month": sale_date.dt.month,
    })

    # Remove non-market and implausible records.
    ppsf = out["price"] / out["sqft"].replace(0, np.nan)
    keep = (
        out["price"].between(50_000, 3_000_000)
        & out["sqft"].between(400, 8_000)
        & out["bedrooms"].between(1, 8)
        & out["house_age"].between(0, 160)
        & ppsf.between(25, 1_500)
        & out[["latitude", "longitude", "walk_score", "lot_size"]].notna().all(axis=1)
    )
    return out[keep].reset_index(drop=True)


def load_data(path: Path | str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"pin": str})
    counts = df["region"].value_counts()
    small = counts[counts < MIN_REGION_SALES].index
    df["region"] = df["region"].where(~df["region"].isin(small), "Other Cook County")
    return df


def build_features(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """One-hot encode categoricals. Pass `columns` to align new rows with the training matrix."""
    X = pd.get_dummies(df[NUMERIC_FEATURES + CATEGORICAL_FEATURES],
                       columns=CATEGORICAL_FEATURES, dtype=float)
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0.0)
    return X


def model_definitions() -> dict:
    """name -> (estimator, needs_scaling)."""
    return {
        "Linear Regression": (LinearRegression(), True),
        "Ridge Regression": (Ridge(alpha=1.0), True),
        "Lasso Regression": (Lasso(alpha=0.0005, max_iter=5000), True),
        "Random Forest": (RandomForestRegressor(n_estimators=150, min_samples_leaf=3,
                                                max_features=0.5, n_jobs=-1,
                                                random_state=RANDOM_STATE), False),
        "Gradient Boosting": (HistGradientBoostingRegressor(max_iter=600, learning_rate=0.06,
                                                            max_leaf_nodes=48,
                                                            random_state=RANDOM_STATE), False),
    }


def train_models(df: pd.DataFrame, cv_folds: int = 5):
    """Train every model on log(price), report metrics in dollars on a 20% hold-out set.

    Returns (trained, results, X_test, y_test, feature_columns).
    trained[name] = (estimator, scaler_or_None)
    results[name] = dict(MAE, RMSE, R2, CV_R2, MAPE, preds)
    """
    X = build_features(df)
    y = df["price"].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE)

    scaler = StandardScaler().fit(X_train)
    X_tr_s, X_te_s = scaler.transform(X_train), scaler.transform(X_test)
    log_y_train = np.log(y_train)
    kfold = KFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE) if cv_folds else None

    trained, results = {}, {}
    for name, (model, scaled) in model_definitions().items():
        Xtr = X_tr_s if scaled else X_train.to_numpy()
        Xte = X_te_s if scaled else X_test.to_numpy()
        model.fit(Xtr, log_y_train)
        preds = np.exp(model.predict(Xte))
        cv = cross_val_score(model, Xtr, log_y_train, cv=kfold, scoring="r2").mean() if cv_folds else np.nan
        results[name] = dict(
            MAE=mean_absolute_error(y_test, preds),
            RMSE=float(np.sqrt(mean_squared_error(y_test, preds))),
            R2=r2_score(y_test, preds),
            CV_R2=cv,
            MAPE=float(np.median(np.abs(preds - y_test) / y_test)),
            preds=preds,
        )
        trained[name] = (model, scaler if scaled else None)

    return trained, results, X_test, pd.Series(y_test), X.columns.tolist()


def predict(trained_entry, row: pd.DataFrame, columns: list[str]) -> float:
    model, scaler = trained_entry
    X = build_features(row, columns)
    X = scaler.transform(X) if scaler is not None else X.to_numpy()
    return float(np.exp(model.predict(X))[0])
