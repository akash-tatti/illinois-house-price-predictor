"""
============================================================
  COOK COUNTY (CHICAGO AREA) HOUSE PRICE PREDICTOR — Streamlit Web App
  Trained on real 2025–2026 home sales from the Cook County Assessor
  Built by Akash Tatti
  Stack: Streamlit · Plotly · Pandas · Scikit-learn
============================================================
  Run with:  python -m streamlit run app.py
============================================================
"""

import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")

import model as hp  # noqa: E402

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Cook County House Price Predictor | Akash Tatti",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;700&display=swap');

  html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #0d1117;
    color: #e6edf3;
  }
  #MainMenu, footer, header { visibility: hidden; }
  .stApp { background: #0d1117; }

  [data-testid="stSidebar"] {
    background: #161b22;
    border-right: 1px solid #21262d;
  }

  [data-testid="metric-container"] {
    background: #161b22;
    border: 1px solid #21262d;
    border-radius: 12px;
    padding: 16px !important;
  }
  [data-testid="stMetricValue"] {
    font-family: 'Space Mono', monospace;
    color: #58a6ff;
    font-size: 26px !important;
  }
  [data-testid="stMetricLabel"] { color: #8b949e; font-size: 13px; }

  .hero {
    background: linear-gradient(135deg, #161b22 0%, #0d1117 100%);
    border: 1px solid #21262d;
    border-radius: 16px;
    padding: 32px 36px;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
  }
  .hero::before {
    content: "";
    position: absolute;
    top: -60px; right: -60px;
    width: 220px; height: 220px;
    background: radial-gradient(circle, #1f6feb33 0%, transparent 70%);
    border-radius: 50%;
  }
  .hero-title {
    font-family: 'Space Mono', monospace;
    font-size: 28px;
    font-weight: 700;
    color: #ffffff;
    margin: 0 0 8px 0;
  }
  .hero-sub { color: #8b949e; font-size: 15px; margin: 0; }
  .tag {
    display: inline-block;
    background: #1f6feb22;
    border: 1px solid #1f6feb55;
    color: #58a6ff;
    border-radius: 20px;
    font-size: 12px;
    font-family: 'Space Mono', monospace;
    padding: 3px 12px;
    margin: 8px 4px 0 0;
  }
  .section-title {
    font-family: 'Space Mono', monospace;
    font-size: 20px;
    font-weight: 700;
    color: #58a6ff;
    border-bottom: 2px solid #21262d;
    padding-bottom: 10px;
    margin-bottom: 20px;
  }
  .pred-box {
    background: linear-gradient(135deg, #1f6feb22, #388bfd11);
    border: 1.5px solid #1f6feb66;
    border-radius: 16px;
    padding: 28px;
    text-align: center;
  }
  .pred-label {
    font-size: 12px; color: #8b949e;
    text-transform: uppercase; letter-spacing: 1px;
    font-family: 'Space Mono', monospace;
  }
  .pred-value {
    font-family: 'Space Mono', monospace;
    font-size: 46px; font-weight: 700;
    color: #58a6ff; line-height: 1.1; margin: 8px 0 0 0;
  }
  .pred-range { color: #3fb950; font-size: 14px; margin-top: 8px; }
  .info-card {
    background: #161b22; border: 1px solid #21262d;
    border-radius: 10px; padding: 16px 20px; margin-bottom: 12px;
  }
  .info-card h4 { margin: 0 0 6px 0; color: #c9d1d9; font-size: 14px; }
  .info-card p  { margin: 0; color: #8b949e; font-size: 13px; line-height: 1.6; }

  /* Author card in sidebar */
  .author-card {
    background: linear-gradient(135deg, #1f6feb15, #1f6feb08);
    border: 1px solid #1f6feb33;
    border-radius: 12px;
    padding: 14px 16px;
    margin-top: 16px;
    text-align: center;
  }
  .author-avatar {
    width: 52px; height: 52px;
    background: linear-gradient(135deg, #1f6feb, #388bfd);
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 22px;
    margin: 0 auto 10px auto;
  }
  .author-name {
    font-family: 'Space Mono', monospace;
    font-size: 14px; font-weight: 700;
    color: #ffffff; margin-bottom: 2px;
  }
  .author-title {
    font-size: 11px; color: #8b949e;
  }

  /* Footer */
  .footer {
    margin-top: 48px;
    padding: 24px 0 8px 0;
    border-top: 1px solid #21262d;
    text-align: center;
    color: #8b949e;
    font-size: 13px;
  }
  .footer span { color: #58a6ff; font-weight: 600; }

  /* Watermark badge */
  .built-by {
    display: inline-block;
    background: #161b22;
    border: 1px solid #21262d;
    border-radius: 20px;
    padding: 4px 14px;
    font-size: 12px;
    color: #8b949e;
    font-family: 'Space Mono', monospace;
    margin-top: 10px;
  }
  .built-by span { color: #58a6ff; }

  .stButton > button {
    background: linear-gradient(135deg, #1f6feb, #388bfd);
    color: white; border: none; border-radius: 8px;
    font-family: 'Space Mono', monospace;
    font-size: 14px; padding: 10px 28px;
    font-weight: 700; width: 100%;
  }
</style>
""", unsafe_allow_html=True)

PLOTLY_LAYOUT = dict(
    paper_bgcolor="#161b22", plot_bgcolor="#161b22",
    font=dict(family="DM Sans", color="#c9d1d9", size=12),
    xaxis=dict(gridcolor="#21262d", zerolinecolor="#21262d", tickfont=dict(color="#8b949e")),
    yaxis=dict(gridcolor="#21262d", zerolinecolor="#21262d", tickfont=dict(color="#8b949e")),
    margin=dict(l=40, r=20, t=40, b=40),
    legend=dict(bgcolor="#0d1117", bordercolor="#21262d", borderwidth=1),
)
COLORS = ["#58a6ff", "#3fb950", "#f0883e", "#d2a8ff", "#ff7b72", "#ffa657"]


# ── Data & models (logic lives in model.py) ───────────────────────────────────
@st.cache_data
def load_data():
    return hp.load_data()


@st.cache_resource
def train(df):
    return hp.train_models(df)


SOURCE_NOTE = (
    "Data: Cook County Assessor's Office open data — arm's-length single-family home sales "
    "recorded since Jan 2025, joined with building characteristics and parcel locations."
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding:16px 0 8px 0;">
      <div style="font-family:'Space Mono',monospace;font-size:17px;font-weight:700;color:#58a6ff;">
        🏠 Chicago-Area Housing
      </div>
      <div style="color:#8b949e;font-size:12px;margin-top:2px;">ML Price Predictor · Cook County, IL</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="author-card">
      <div class="author-avatar">👨‍💻</div>
      <div class="author-name">Akash Tatti</div>
      <div class="author-title">Data Analyst · Data Scientist</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    page = st.radio("Navigation", [
        "📊  Overview & EDA",
        "🤖  Model Training",
        "🔮  Predict Price",
        "📖  How It Works",
    ], label_visibility="collapsed")

    st.markdown("---")
    st.markdown(f"""
    <div style="color:#8b949e;font-size:12px;line-height:1.7;">
      <b style="color:#c9d1d9;">Real data</b><br>{SOURCE_NOTE}
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div style="color:#8b949e;font-size:11px;text-align:center;line-height:1.7;">
      Built by <span style="color:#58a6ff;font-weight:600;">Akash Tatti</span><br>
      © 2026 · MIT License
    </div>
    """, unsafe_allow_html=True)


with st.spinner("Loading Cook County home sales..."):
    df = load_data()

with st.spinner("Training 5 ML models on real sales (first load takes ~1 minute)..."):
    trained_models, model_results, X_test, y_test, FEATURE_COLS = train(df)

best_name = max(model_results, key=lambda k: model_results[k]["R2"])
n_regions = df["region"].nunique()


def render_footer():
    st.markdown("""
    <div class="footer">
      Cook County House Price Predictor &nbsp;·&nbsp;
      Built by <span>Akash Tatti</span> &nbsp;·&nbsp;
      Python · Streamlit · Scikit-learn · Plotly &nbsp;·&nbsp;
      Data: Cook County Assessor (open data)
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW & EDA
# ══════════════════════════════════════════════════════════════════════════════
if page == "📊  Overview & EDA":
    st.markdown(f"""
    <div class="hero">
      <div class="hero-title">🏙️ Chicago-Area Housing Market Analysis</div>
      <p class="hero-sub">Real single-family home sales across Chicago neighborhoods and Cook County suburbs.</p>
      <span class="tag">Real sales</span>
      <span class="tag">{len(df):,} homes</span>
      <span class="tag">{n_regions} regions</span>
      <span class="tag">2025–2026</span>
      <br>
      <div class="built-by">Built by <span>Akash Tatti</span></div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Home Sales", f"{len(df):,}")
    c2.metric("Median Price", f"${df['price'].median()/1000:.0f}K")
    c3.metric("Median Size", f"{df['sqft'].median():,.0f} sqft")
    c4.metric("Chicago Share", f"{df['is_chicago'].mean()*100:.0f}%")

    st.markdown("---")
    st.markdown('<div class="section-title">Price Distribution</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([2, 1])
    with col1:
        fig = px.histogram(df, x="price", nbins=80, color_discrete_sequence=[COLORS[0]],
                           labels={"price": "Sale Price (USD)"}, range_x=[0, 1_500_000])
        fig.add_vline(x=df["price"].median(), line_dash="dash", line_color=COLORS[1],
                      annotation_text=f"Median ${df['price'].median()/1000:.0f}K",
                      annotation_font_color=COLORS[1])
        fig.update_layout(**PLOTLY_LAYOUT, title="Distribution of Sale Prices (up to $1.5M shown)",
                          bargap=0.03, showlegend=False)
        st.plotly_chart(fig, width="stretch")

    with col2:
        stats = df["price"].describe()
        for label, key in [("Min", "min"), ("25th %ile", "25%"),
                           ("Median", "50%"), ("75th %ile", "75%"), ("Max", "max")]:
            st.metric(label, f"${stats[key]/1000:,.0f}K")

    st.markdown("---")
    st.markdown('<div class="section-title">Median Price by Region</div>', unsafe_allow_html=True)
    reg = (df[df["region"] != "Other Cook County"].groupby("region")["price"]
           .agg(["median", "count"]).sort_values("median"))
    top = pd.concat([reg.head(10), reg.tail(10)])
    fig_reg = go.Figure(go.Bar(
        x=top["median"] / 1000, y=top.index, orientation="h",
        marker_color=[COLORS[1] if v >= reg["median"].median() else COLORS[0] for v in top["median"]],
        text=[f"${v:.0f}K · {n:,} sales" for v, n in zip(top["median"] / 1000, top["count"])],
        textposition="outside", textfont=dict(color="white", size=11),
    ))
    fig_reg.update_layout(**PLOTLY_LAYOUT, title="10 Most and 10 Least Expensive Regions (median sale)",
                          xaxis_title="Median Price ($000s)", height=620, showlegend=False)
    st.plotly_chart(fig_reg, width="stretch")

    st.markdown("---")
    st.markdown('<div class="section-title">🗺️ Geographic Price Map — Cook County</div>', unsafe_allow_html=True)
    map_df = df.sample(min(6000, len(df)), random_state=0)
    fig_map = px.scatter_map(
        map_df, lat="latitude", lon="longitude", color=np.log10(map_df["price"]),
        color_continuous_scale="Blues", zoom=8.6, center={"lat": 41.84, "lon": -87.80},
        hover_data={"price": ":$,.0f", "sqft": True, "bedrooms": True, "region": True,
                    "latitude": False, "longitude": False},
        map_style="carto-darkmatter", opacity=0.7,
    )
    fig_map.update_traces(marker=dict(size=5))
    fig_map.update_layout(
        paper_bgcolor="#161b22", margin=dict(l=0, r=0, t=10, b=0), height=560,
        coloraxis_colorbar=dict(title="Price", tickvals=[5, 5.5, 6],
                                ticktext=["$100K", "$316K", "$1M"],
                                tickfont=dict(color="#8b949e"), title_font=dict(color="#c9d1d9")),
    )
    st.plotly_chart(fig_map, width="stretch")
    st.caption("A random sample of 6,000 sales is plotted to keep the map responsive.")

    st.markdown("---")
    st.markdown('<div class="section-title">Feature Relationships</div>', unsafe_allow_html=True)
    col_a, col_b = st.columns(2)
    sample = df.sample(3000, random_state=1)
    with col_a:
        fig2 = px.scatter(sample, x="sqft", y="price", color="is_chicago", opacity=0.4,
                          log_y=True, color_continuous_scale=[COLORS[0], COLORS[2]],
                          labels={"sqft": "Square Footage", "price": "Price ($, log scale)"})
        fig2.update_layout(**PLOTLY_LAYOUT, title="Square Footage vs Price (orange = Chicago)",
                           coloraxis_showscale=False)
        st.plotly_chart(fig2, width="stretch")
    with col_b:
        fig3 = px.box(df, x="basement", y="price", log_y=True,
                      color_discrete_sequence=[COLORS[3]],
                      labels={"basement": "Basement type", "price": "Price ($, log scale)"})
        fig3.update_layout(**PLOTLY_LAYOUT, title="Price by Basement Type")
        st.plotly_chart(fig3, width="stretch")

    st.markdown('<div class="section-title">Correlation Matrix</div>', unsafe_allow_html=True)
    num_cols = ["price", "sqft", "lot_size", "bedrooms", "bathrooms", "house_age",
                "garage_spaces", "fireplaces", "walk_score", "has_central_air"]
    corr = df[num_cols].corr().round(2)
    fig_c = px.imshow(corr, text_auto=True, aspect="auto",
                      color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
    fig_c.update_layout(**PLOTLY_LAYOUT, title="Feature Correlation Matrix", height=460,
                        coloraxis_colorbar=dict(tickfont=dict(color="#8b949e"),
                                                title_font=dict(color="#c9d1d9")))
    st.plotly_chart(fig_c, width="stretch")

    render_footer()

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — MODEL TRAINING
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🤖  Model Training":
    st.markdown("""
    <div class="hero">
      <div class="hero-title">🤖 Model Training & Evaluation</div>
      <p class="hero-sub">5 regression models trained on log(price) and scored in dollars on a held-out 20% of real sales.</p>
      <span class="tag">5 Models</span>
      <span class="tag">5-fold CV</span>
      <span class="tag">80/20 Split</span>
      <br>
      <div class="built-by">Built by <span>Akash Tatti</span></div>
    </div>
    """, unsafe_allow_html=True)

    br = model_results[best_name]
    st.success(f"🏆 **Best Model: {best_name}** — R² = {br['R2']:.3f}  |  MAE = ${br['MAE']:,.0f}  |  "
               f"median error {br['MAPE']*100:.1f}%")

    st.markdown('<div class="section-title">Model Comparison Table</div>', unsafe_allow_html=True)
    comp = pd.DataFrame({
        "Model": list(model_results.keys()),
        "R² (test, $)": [f"{v['R2']:.3f}" for v in model_results.values()],
        "MAE ($)": [f"${v['MAE']:,.0f}" for v in model_results.values()],
        "RMSE ($)": [f"${v['RMSE']:,.0f}" for v in model_results.values()],
        "Median % error": [f"{v['MAPE']*100:.1f}%" for v in model_results.values()],
        "CV R² (log price)": [f"{v['CV_R2']:.3f}" for v in model_results.values()],
    }).set_index("Model")
    st.dataframe(comp, width="stretch")

    st.markdown("---")
    col1, col2 = st.columns(2)
    names = list(model_results.keys())
    with col1:
        r2s = [v["R2"] * 100 for v in model_results.values()]
        fig_r2 = go.Figure(go.Bar(
            x=[n.replace(" ", "<br>") for n in names], y=r2s,
            marker_color=[COLORS[1] if n == best_name else COLORS[0] for n in names],
            text=[f"{v:.1f}%" for v in r2s], textposition="outside",
            textfont=dict(color="white", size=12),
        ))
        fig_r2.update_layout(**PLOTLY_LAYOUT, title="R² Score (%)", yaxis_range=[0, 105], showlegend=False)
        st.plotly_chart(fig_r2, width="stretch")
    with col2:
        maes = [v["MAE"] / 1000 for v in model_results.values()]
        fig_mae = go.Figure(go.Bar(
            x=[n.replace(" ", "<br>") for n in names], y=maes,
            marker_color=[COLORS[1] if n == best_name else COLORS[2] for n in names],
            text=[f"${v:.0f}K" for v in maes], textposition="outside",
            textfont=dict(color="white", size=12),
        ))
        fig_mae.update_layout(**PLOTLY_LAYOUT, title="Mean Absolute Error ($000s)",
                              showlegend=False, yaxis_title="MAE ($000s)")
        st.plotly_chart(fig_mae, width="stretch")

    st.markdown('<div class="section-title">Actual vs Predicted</div>', unsafe_allow_html=True)
    sel = st.selectbox("Choose model:", names, index=names.index(best_name))
    act = y_test.to_numpy() / 1000
    pred = model_results[sel]["preds"] / 1000
    pct10 = (np.abs((pred - act) / act) <= 0.10).mean() * 100
    fig_ap = go.Figure()
    fig_ap.add_trace(go.Scatter(x=act, y=pred, mode="markers",
                                marker=dict(color=COLORS[0], opacity=0.25, size=4), name="Predictions"))
    lim = [act.min(), np.percentile(act, 99.5)]
    fig_ap.add_trace(go.Scatter(x=lim, y=lim, mode="lines",
                                line=dict(color=COLORS[4], width=2, dash="dash"), name="Perfect"))
    fig_ap.update_layout(**PLOTLY_LAYOUT,
                         title=f"{sel} — {pct10:.1f}% of predictions within ±10% of the sale price",
                         xaxis_title="Actual Price ($000s)", yaxis_title="Predicted Price ($000s)")
    fig_ap.update_xaxes(range=[0, lim[1]])
    fig_ap.update_yaxes(range=[0, lim[1]])
    st.plotly_chart(fig_ap, width="stretch")

    st.markdown('<div class="section-title">Feature Importance — Random Forest</div>', unsafe_allow_html=True)
    rf_model, _ = trained_models["Random Forest"]
    imps = pd.Series(rf_model.feature_importances_, index=FEATURE_COLS).nlargest(12).sort_values()
    fig_imp = go.Figure(go.Bar(
        x=imps.values, y=imps.index, orientation="h",
        marker_color=[COLORS[1] if i == imps.idxmax() else COLORS[0] for i in imps.index],
    ))
    fig_imp.update_layout(**PLOTLY_LAYOUT, title="Top 12 Most Important Features",
                          xaxis_title="Importance Score", height=420, showlegend=False)
    st.plotly_chart(fig_imp, width="stretch")

    st.markdown('<div class="section-title">Residual Analysis</div>', unsafe_allow_html=True)
    residuals = pred - act
    col3, col4 = st.columns(2)
    with col3:
        fig_res = go.Figure(go.Scatter(x=pred, y=residuals, mode="markers",
                                       marker=dict(color=COLORS[3], opacity=0.25, size=4)))
        fig_res.add_hline(y=0, line_dash="dash", line_color=COLORS[4], line_width=2)
        fig_res.update_layout(**PLOTLY_LAYOUT, title="Residuals vs Predicted",
                              xaxis_title="Predicted ($000s)", yaxis_title="Residual ($000s)")
        st.plotly_chart(fig_res, width="stretch")
    with col4:
        clipped = np.clip(residuals, -600, 600)
        fig_res2 = go.Figure(go.Histogram(x=clipped, nbinsx=60, marker_color=COLORS[2], opacity=0.85))
        fig_res2.add_vline(x=0, line_dash="dash", line_color=COLORS[4], line_width=2)
        fig_res2.update_layout(**PLOTLY_LAYOUT, title="Residual Distribution (clipped at ±$600K)",
                               xaxis_title="Residual ($000s)", yaxis_title="Count")
        st.plotly_chart(fig_res2, width="stretch")

    render_footer()

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — PREDICT PRICE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔮  Predict Price":
    st.markdown(f"""
    <div class="hero">
      <div class="hero-title">🔮 Live Price Predictor</div>
      <p class="hero-sub">Describe a single-family home in Cook County and get an instant estimate.</p>
      <span class="tag">Real-time</span>
      <span class="tag">5 Models</span>
      <span class="tag">{n_regions} regions</span>
      <br>
      <div class="built-by">Built by <span>Akash Tatti</span></div>
    </div>
    """, unsafe_allow_html=True)

    # Each region's typical location and walkability, taken from the data.
    region_profile = df.groupby("region").agg(
        latitude=("latitude", "median"), longitude=("longitude", "median"),
        walk_score=("walk_score", "median"), is_chicago=("is_chicago", "max"),
        sales=("price", "size")).sort_index()
    region_list = region_profile.index.tolist()
    default_region = "Oak Park" if "Oak Park" in region_list else region_list[0]

    col_in, col_out = st.columns([1, 1], gap="large")
    with col_in:
        st.markdown("#### 🏡 Home Details")
        names = list(trained_models.keys())
        pred_model = st.selectbox("Model", names,
                                  index=names.index(best_name))
        region_sel = st.selectbox("Region / Chicago community area", region_list,
                                  index=region_list.index(default_region))
        sqft_val = st.slider("Square Footage", 500, 6000, 1600, 50)
        beds_val = st.slider("Bedrooms", 1, 7, 3)
        baths_val = st.slider("Bathrooms (half bath = 0.5)", 1.0, 6.0, 2.0, 0.5)
        year_val = st.slider("Year Built", 1880, 2025, 1955)
        garage_val = st.slider("Garage Spaces", 0.0, 4.0, 2.0, 0.5)
        lot_val = st.slider("Lot Size (sqft)", 1500, 40000, 6000, 250)
        basement = st.selectbox("Basement", sorted(df["basement"].unique()))
        stories = st.selectbox("Style", sorted(df["stories"].unique()))
        exterior = st.selectbox("Exterior", sorted(df["exterior"].unique()))
        air = st.checkbox("Central A/C", value=True)
        fireplaces = st.slider("Fireplaces", 0, 3, 0)

    with col_out:
        st.markdown("#### 💰 Prediction")
        prof = region_profile.loc[region_sel]
        row = pd.DataFrame([{
            "sqft": sqft_val, "lot_size": lot_val, "bedrooms": beds_val, "bathrooms": baths_val,
            "house_age": 2026 - year_val, "fireplaces": fireplaces, "garage_spaces": garage_val,
            "has_central_air": int(air), "walk_score": prof["walk_score"], "flood_zone": 0,
            "latitude": prof["latitude"], "longitude": prof["longitude"],
            "is_chicago": int(prof["is_chicago"]), "sale_month": 6,
            "region": region_sel, "basement": basement, "stories": stories, "exterior": exterior,
        }])
        pred_val = hp.predict(trained_models[pred_model], row, FEATURE_COLS)
        mape = model_results[pred_model]["MAPE"]

        st.markdown(f"""
        <div class="pred-box">
          <div class="pred-label">Estimated Sale Price — {region_sel}</div>
          <div class="pred-value">${pred_val:,.0f}</div>
          <div class="pred-range">
            Typical range (± median error {mape*100:.0f}%): ${pred_val*(1-mape):,.0f} – ${pred_val*(1+mape):,.0f}
          </div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

        all_p = pd.DataFrame([{"Model": mn, "Price": hp.predict(entry, row, FEATURE_COLS)}
                              for mn, entry in trained_models.items()])
        fig_cmp = go.Figure(go.Bar(
            x=all_p["Model"].str.replace(" ", "<br>"), y=all_p["Price"] / 1000,
            marker_color=[COLORS[1] if n == pred_model else COLORS[0] for n in all_p["Model"]],
            text=[f"${v:.0f}K" for v in all_p["Price"] / 1000], textposition="outside",
            textfont=dict(color="white", size=12),
        ))
        fig_cmp.update_layout(**PLOTLY_LAYOUT, title="All Model Estimates ($000s)",
                              yaxis_title="Estimate ($000s)", showlegend=False, height=290)
        st.plotly_chart(fig_cmp, width="stretch")

        r2p = model_results[pred_model]["R2"] * 100
        st.markdown(f"""
        <div class="info-card">
          <h4>📊 Model Confidence</h4>
          <p><b>{pred_model}</b> — R² {r2p:.1f}% on held-out sales; half of its predictions land within
          {mape*100:.0f}% of the real sale price.</p>
        </div>
        <div class="info-card">
          <h4>📍 {region_sel}</h4>
          <p>{int(prof['sales']):,} sales in the data · median walk score {prof['walk_score']:.0f}.
          Location and walkability are filled in from the region's typical home.</p>
        </div>
        """, unsafe_allow_html=True)

    render_footer()

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — HOW IT WORKS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📖  How It Works":
    st.markdown("""
    <div class="hero">
      <div class="hero-title">📖 How It Works</div>
      <p class="hero-sub">The full ML pipeline — from public property records to live predictions.</p>
      <br>
      <div class="built-by">Built by <span>Akash Tatti</span></div>
    </div>
    """, unsafe_allow_html=True)

    steps = [
        ("1. Real Data from the Cook County Assessor",
         "scripts/fetch_data.py pulls recorded sales, building characteristics and parcel locations from the "
         "Assessor's open data portal (Socrata API) and joins them on parcel ID (PIN) and year."),
        ("2. Cleaning",
         "Only single-family homes (Assessor classes 202–210, 234, 278). The Assessor's own flags remove "
         "non-market sales (quit-claim deeds, sales under $10K, multi-parcel sales, repeat sales within a year). "
         "Implausible records (e.g. under 400 sqft or under $25/sqft) are dropped."),
        ("3. Feature Engineering",
         "Bathrooms = full + 0.5 × half baths, house age at time of sale, garage size parsed from text, "
         "CMAP walkability score, FEMA flood zone, and a region label: Chicago community area or suburb "
         f"(regions with fewer than {hp.MIN_REGION_SALES} sales are grouped as 'Other Cook County')."),
        ("4. Log-Price Target",
         "Prices are right-skewed, so models learn log(price) and predictions are converted back to dollars. "
         "This stops a few $2M homes from dominating the fit."),
        ("5. Train-Test Split",
         "80% of sales train the models; 20% are held out. All reported R², MAE and RMSE are on the held-out "
         "sales, in dollars. Cross-validation (5-fold) is run on the training set."),
        ("6. 5 Models",
         "Linear, Ridge and Lasso (scaled features) as interpretable baselines; Random Forest and Histogram "
         "Gradient Boosting to capture non-linear location and size effects."),
        ("7. Testing & CI",
         "Unit tests (pytest) check the cleaning rules and that the trained model beats a minimum R². "
         "GitHub Actions runs linting, the tests and a Docker build on every push."),
    ]
    for title, body in steps:
        st.markdown(f"""
        <div class="info-card">
          <h4>{title}</h4>
          <p>{body}</p>
        </div>
        """, unsafe_allow_html=True)

    render_footer()
