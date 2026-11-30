# 🏠 Cook County House Price Predictor
### End-to-end ML web app trained on real Chicago-area home sales

[![CI](https://github.com/akash-tatti/illinois-house-price-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/akash-tatti/illinois-house-price-predictor/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.50%2B-red)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3%2B-orange)

Predicts the sale price of single-family homes in **Cook County, Illinois** (Chicago and its suburbs) from
**40,855 real arm's-length sales recorded January 2025 – September 2026**, pulled from the
[Cook County Assessor's open data portal](https://datacatalog.cookcountyil.gov).

---

## 📈 Results (held-out 20% of sales, in dollars)

| Model | R² | MAE | Median % error | 5-fold CV R² (log price) |
|---|---|---|---|---|
| Linear Regression | 0.763 | $109,462 | 18.7% | 0.763 |
| Ridge Regression | 0.763 | $109,462 | 18.7% | 0.763 |
| Lasso Regression | 0.761 | $109,589 | 18.6% | 0.763 |
| Random Forest | 0.864 | $92,452 | 16.6% | 0.794 |
| **Gradient Boosting (HistGB)** | **0.873** | **$90,256** | **16.2%** | **0.802** |

Median sale price in the data is $360K, so the best model's typical miss is about $58K.
Tree ensembles beat the linear baselines by ~11 R² points because location and size effects are non-linear
(an extra 500 sqft is worth far more on Chicago's North Side than in the south suburbs).

---

## 🚀 Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py          # → http://localhost:8501
```

Or with Docker:

```bash
docker build -t house-price-predictor .
docker run -p 8501:8501 house-price-predictor
```

Refresh the data from the Assessor's API (about a minute):

```bash
python scripts/fetch_data.py --start 2025-01-01 --out data/cook_county_sales.csv
```

---

## 🗂️ Data

| Assessor dataset | Used for |
|---|---|
| Parcel Sales (`wvhk-k5uv`) | Sale price and date |
| Single & Multi-Family Improvement Characteristics (`x54s-btds`) | Sqft, lot, beds, baths, year built, garage, basement, A/C, style, exterior |
| Parcel Universe (`nj4t-kc8j`) | Latitude/longitude, municipality, Chicago community area, CMAP walk score, FEMA flood zone |

**Cleaning:** single-family classes only (202–210, 234, 278); the Assessor's own flags drop non-market sales
(non-standard deed types such as quit claims, sales under $10K, multi-parcel sales, resales within 365 days); multi-building parcels
and implausible records (<400 sqft, <$25 or >$1,500 per sqft, $50K–$3M price band) are removed.

## 🧠 Features

`sqft`, `lot_size`, `bedrooms`, `bathrooms` (full + 0.5 × half), `house_age` at sale, `fireplaces`, `garage_spaces`,
`has_central_air`, `walk_score`, `flood_zone`, `latitude`, `longitude`, `is_chicago`, `sale_month`, and one-hot
`region` (102 regions: 38 Chicago community areas and 64 suburbs with ≥150 sales, plus "Other Cook County"), `basement`, `stories`, `exterior`.
Models are trained on **log(price)** and scored after converting back to dollars.

## 📊 App Pages

1. **Overview & EDA** — price distribution, most/least expensive regions, interactive Cook County price map, correlations
2. **Model Training** — comparison table, actual vs predicted, feature importances, residual analysis
3. **Predict Price** — pick a region and home details, compare all 5 models' estimates
4. **How It Works** — the pipeline step by step

## ✅ Testing & CI

`pytest` covers the cleaning rules (derived features, filters, region labels), checks the committed dataset has no
missing values, and asserts Gradient Boosting reaches R² > 0.7 on a hold-out set.
GitHub Actions (`.github/workflows/ci.yml`) runs `ruff`, the tests, a Docker build, and a health-check smoke test
of the running container on every push and pull request.

```
├── app.py                  ← Streamlit UI
├── model.py                ← cleaning, features, training, prediction
├── scripts/fetch_data.py   ← downloads and joins Assessor data
├── data/cook_county_sales.csv
├── tests/test_model.py
├── Dockerfile
└── .github/workflows/ci.yml
```

## ⚠️ Limitations

Assessor characteristics can lag renovations, interior condition is mostly recorded as "Average", and the model
covers Cook County single-family homes only (no condos or other counties).

---

*Built by Akash Tatti · Data: Cook County Assessor's Office (public open data)*
