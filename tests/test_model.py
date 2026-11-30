import numpy as np
import pandas as pd
import pytest

import model as hp


def _raw_row(**overrides):
    row = {
        "pin": "16111140110000", "sale_date": "2025-06-01T00:00:00.000", "sale_price": 350000,
        "char_bldg_sf": 1500, "char_land_sf": 5000, "char_beds": 3, "char_fbath": 2, "char_hbath": 1,
        "char_yrblt": 1950, "char_frpl": 1, "char_gar1_size": "2.5 cars", "char_air": "Central A/C",
        "char_bsmt": "Full", "char_type_resd": "2 Story", "char_ext_wall": "Frame",
        "access_cmap_walk_total_score": 60, "env_flood_fema_sfha": False, "lat": 41.88, "lon": -87.78,
        "cook_municipality_name": "VILLAGE OF OAK PARK", "chicago_community_area_name": None,
    }
    row.update(overrides)
    return row


def test_clean_sales_derives_features():
    out = hp.clean_sales(pd.DataFrame([_raw_row()]))
    r = out.iloc[0]
    assert r["bathrooms"] == 2.5
    assert r["garage_spaces"] == 2.5
    assert r["house_age"] == 75
    assert r["region"] == "Oak Park"
    assert r["has_central_air"] == 1 and r["is_chicago"] == 0


def test_clean_sales_labels_chicago_community_areas():
    raw = pd.DataFrame([_raw_row(cook_municipality_name="CITY OF CHICAGO",
                                 chicago_community_area_name="LINCOLN PARK")])
    assert hp.clean_sales(raw).iloc[0]["region"] == "Chicago: Lincoln Park"


@pytest.mark.parametrize("overrides", [
    {"sale_price": 20_000},        # below market floor
    {"char_bldg_sf": 200},         # implausibly small
    {"char_beds": 0},
    {"sale_price": 2_000_000, "char_bldg_sf": 900},  # > $1,500 / sqft
])
def test_clean_sales_drops_implausible_records(overrides):
    assert hp.clean_sales(pd.DataFrame([_raw_row(**overrides)])).empty


def test_dataset_is_clean():
    df = hp.load_data()
    assert len(df) > 30_000
    feats = hp.build_features(df)
    assert not feats.isna().any().any()
    assert df["price"].between(50_000, 3_000_000).all()


def test_models_beat_baseline_on_holdout():
    df = hp.load_data().sample(8000, random_state=0).reset_index(drop=True)
    trained, results, _, _, cols = hp.train_models(df, cv_folds=0)
    assert set(results) == set(hp.model_definitions())
    # Tree models should explain well over half the variance in real sale prices.
    assert results["Gradient Boosting"]["R2"] > 0.7
    row = df.iloc[[0]]
    price = hp.predict(trained["Gradient Boosting"], row, cols)
    assert np.isfinite(price) and price > 0
