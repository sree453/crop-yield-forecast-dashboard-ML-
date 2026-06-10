import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import LabelEncoder, PolynomialFeatures, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings("ignore")

# ─── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Crop Yield Forecast Dashboard",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #2d6a4f;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #6c757d;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: #f8f9fa;
        border-left: 4px solid #2d6a4f;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        margin-bottom: 1rem;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #2d6a4f;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #6c757d;
        margin-top: 0.2rem;
    }
    .section-header {
        font-size: 1.15rem;
        font-weight: 600;
        color: #2d6a4f;
        border-bottom: 2px solid #95d5b2;
        padding-bottom: 0.4rem;
        margin-bottom: 1.2rem;
        margin-top: 1.5rem;
    }
    .yield-result {
        background: linear-gradient(135deg, #2d6a4f, #52b788);
        color: white;
        border-radius: 12px;
        padding: 1.5rem 2rem;
        text-align: center;
        margin: 1.5rem 0;
    }
    .yield-result-value {
        font-size: 2.8rem;
        font-weight: 800;
    }
    .yield-result-label {
        font-size: 1rem;
        opacity: 0.85;
        margin-top: 0.3rem;
    }
    .info-box {
        background: #d8f3dc;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        font-size: 0.9rem;
        color: #1b4332;
        margin-bottom: 1rem;
    }
    .warning-box {
        background: #fff3cd;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        font-size: 0.9rem;
        color: #664d03;
        margin-bottom: 1rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background: #f0f4f0;
        border-radius: 8px;
        padding: 0.4rem 1.2rem;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)


# ─── Data Loading ────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    """
    Load dataset from CSV or generate synthetic data for demo.
    Dataset: https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset
    Expected columns: Area, Item, Year, hg/ha_yield, average_rain_fall_mm_per_year,
                       pesticides_tonnes, avg_temp
    """
    try:
        df = pd.read_csv("yield_df.csv")
        # Rename columns for clarity
        # FIX: removed redundant "pesticides_tonnes" -> "pesticides_tonnes" rename
        df = df.rename(columns={
            "hg/ha_yield": "yield_hg_ha",
            "average_rain_fall_mm_per_year": "rainfall_mm",
            "avg_temp": "avg_temp_c"
        })
        df = df.dropna()
        return df, False  # False = real data
    except FileNotFoundError:
        return generate_synthetic_data(), True  # True = synthetic


def generate_synthetic_data():
    """Synthetic dataset for demo when CSV is not yet downloaded."""
    np.random.seed(42)
    countries = ["India", "USA", "Brazil", "China", "Germany", "Australia",
                 "France", "Canada", "Argentina", "Pakistan"]
    crops = ["Wheat", "Rice", "Maize", "Soybeans", "Potatoes", "Sugarcane",
             "Cotton", "Millet", "Barley", "Cassava"]
    years = list(range(1994, 2014))

    rows = []
    for country in countries:
        base_temp = np.random.uniform(10, 30)
        base_rain = np.random.uniform(300, 1800)
        for crop in crops:
            for year in years:
                rainfall = base_rain + np.random.normal(0, 80)
                temp = base_temp + np.random.normal(0, 1.5)
                pesticides = np.random.exponential(50)
                yield_val = (
                    5000
                    + rainfall * 2.5
                    - (rainfall - 900) ** 2 * 0.003
                    + temp * 80
                    - (temp - 20) ** 2 * 15
                    + pesticides * 3
                    + np.random.normal(0, 800)
                    + (year - 1994) * 50
                )
                yield_val = max(500, yield_val)
                rows.append({
                    "Area": country,
                    "Item": crop,
                    "Year": year,
                    "yield_hg_ha": round(yield_val, 1),
                    "rainfall_mm": round(max(50, rainfall), 1),
                    "pesticides_tonnes": round(max(0.1, pesticides), 2),
                    "avg_temp_c": round(temp, 1)
                })
    return pd.DataFrame(rows)


# FIX: changed @st.cache_resource to @st.cache_data to avoid cross-user cache pollution
@st.cache_data
def train_models(df):
    """Train Linear, Ridge, Lasso, and Polynomial regression models."""
    le_area = LabelEncoder()
    le_item = LabelEncoder()

    df = df.copy()
    df["Area_enc"] = le_area.fit_transform(df["Area"])
    df["Item_enc"] = le_item.fit_transform(df["Item"])

    features = ["Area_enc", "Item_enc", "Year", "rainfall_mm",
                "pesticides_tonnes", "avg_temp_c"]
    X = df[features]
    y = df["yield_hg_ha"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Lasso Regression": Lasso(alpha=1.0),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train_s, y_train)
        preds = model.predict(X_test_s)
        results[name] = {
            "model": model,
            "r2": r2_score(y_test, preds),
            "rmse": np.sqrt(mean_squared_error(y_test, preds)),
            "mae": mean_absolute_error(y_test, preds),
            "preds": preds,
            "y_test": y_test
        }

    # Polynomial (degree=2) — has its own internal scaler, so expects raw input
    poly_pipe = Pipeline([
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ("scaler", StandardScaler()),
        ("lr", LinearRegression())
    ])
    poly_pipe.fit(X_train, y_train)
    poly_preds = poly_pipe.predict(X_test)
    results["Polynomial (deg 2)"] = {
        "model": poly_pipe,
        "r2": r2_score(y_test, poly_preds),
        "rmse": np.sqrt(mean_squared_error(y_test, poly_preds)),
        "mae": mean_absolute_error(y_test, poly_preds),
        "preds": poly_preds,
        "y_test": y_test
    }

    return results, scaler, le_area, le_item, X_test, y_test, features


# ─── App Layout ─────────────────────────────────────────────────────────────────
st.markdown('<div class="main-header">🌾 Crop Yield Forecast Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Predict and analyze crop yields using regression models — powered by real agricultural data</div>', unsafe_allow_html=True)

# Load data
df, is_synthetic = load_data()

if is_synthetic:
    st.markdown("""
    <div class="warning-box">
    ⚠️ <strong>Demo mode:</strong> Using synthetic data. Download the real dataset from
    <a href="https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset" target="_blank">Kaggle</a>
    and place <code>yield_df.csv</code> in the same folder as <code>app.py</code>.
    </div>
    """, unsafe_allow_html=True)

# Train models
model_results, scaler, le_area, le_item, X_test, y_test, features = train_models(df)
best_model_name = max(model_results, key=lambda k: model_results[k]["r2"])
best_model = model_results[best_model_name]


# ─── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Prediction Settings")
    st.markdown("---")

    countries = sorted(df["Area"].unique())
    crops = sorted(df["Item"].unique())

    selected_country = st.selectbox(
        "🌍 Country", countries,
        index=countries.index("India") if "India" in countries else 0
    )
    selected_crop = st.selectbox("🌱 Crop Type", crops)

    st.markdown("---")
    st.markdown("### 🌦 Climate Conditions")

    rain_min = float(df["rainfall_mm"].min())
    rain_max = float(df["rainfall_mm"].max())
    rain_mean = float(df[df["Area"] == selected_country]["rainfall_mm"].mean())
    rainfall = st.slider("Rainfall (mm/year)", rain_min, rain_max, rain_mean, step=10.0)

    temp_min = float(df["avg_temp_c"].min())
    temp_max = float(df["avg_temp_c"].max())
    temp_mean = float(df[df["Area"] == selected_country]["avg_temp_c"].mean())
    avg_temp = st.slider("Avg. Temperature (°C)", temp_min, temp_max, temp_mean, step=0.5)

    pest_min = float(df["pesticides_tonnes"].min())
    pest_max = float(df["pesticides_tonnes"].max())  # FIX: removed hardcoded 500 cap
    pesticides = st.slider("Pesticide Use (tonnes)", pest_min, pest_max, min(50.0, pest_max), step=1.0)

    year = st.slider(
        "Year",
        int(df["Year"].min()),
        int(df["Year"].max()) + 5,
        int(df["Year"].max())
    )

    st.markdown("---")
    st.markdown("### 🤖 Model Selection")
    selected_model_name = st.selectbox(
        "Regression Model",
        list(model_results.keys()),
        index=list(model_results.keys()).index(best_model_name)
    )
    selected_model_info = model_results[selected_model_name]

    st.markdown(f"""
    <div class="info-box">
    ✅ <strong>Best model:</strong> {best_model_name}<br>
    R² Score: <strong>{best_model['r2']:.3f}</strong>
    </div>
    """, unsafe_allow_html=True)


# ─── Predict ────────────────────────────────────────────────────────────────────
def predict_yield(country, crop, year, rainfall, pesticides, temp, model_info, model_name):
    """
    Predict yield for given inputs.
    Returns predicted yield in hg/ha, or None if prediction fails.
    """
    try:
        area_enc = le_area.transform([country])[0]
        item_enc = le_item.transform([crop])[0]
        X_input = np.array([[area_enc, item_enc, year, rainfall, pesticides, temp]])
        model = model_info["model"]
        # FIX: Polynomial pipeline has its own internal scaler — pass raw input
        # Other models use the external scaler fitted during training
        if model_name == "Polynomial (deg 2)":
            pred = model.predict(X_input)[0]
        else:
            X_scaled = scaler.transform(X_input)
            pred = model.predict(X_scaled)[0]
        return max(0, pred)
    except Exception as e:
        # FIX: surface the error to the user instead of silently returning None
        st.warning(f"⚠️ Prediction failed: {e}")
        return None


predicted_yield = predict_yield(
    selected_country, selected_crop, year,
    rainfall, pesticides, avg_temp,
    selected_model_info, selected_model_name
)

predicted_tonnes = predicted_yield / 10000 if predicted_yield is not None else 0


# ─── Tabs ───────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "🔮 Prediction", "📊 Exploratory Analysis", "📈 Model Performance", "🔄 What-If Analysis"
])


# ══════════════════════════════════════════════════════════════════════
# TAB 1 — PREDICTION
# ══════════════════════════════════════════════════════════════════════
with tab1:
    col_main, col_side = st.columns([2, 1])

    with col_main:
        st.markdown(f"""
        <div class="yield-result">
            <div class="yield-result-label">Predicted Yield for {selected_crop} in {selected_country} ({year})</div>
            <div class="yield-result-value">{predicted_tonnes:.2f} t/ha</div>
            <div class="yield-result-label">{predicted_yield:,.0f} hg/ha &nbsp;|&nbsp; Model: {selected_model_name}</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="section-header">Historical Yield Trend</div>', unsafe_allow_html=True)
        filtered = df[(df["Area"] == selected_country) & (df["Item"] == selected_crop)].sort_values("Year")
        if not filtered.empty:
            fig, ax = plt.subplots(figsize=(9, 3.5))
            ax.plot(filtered["Year"], filtered["yield_hg_ha"] / 10000,
                    color="#2d6a4f", linewidth=2.5, marker="o", markersize=4, label="Historical")
            ax.axhline(predicted_tonnes, color="#f4a261", linestyle="--",
                       linewidth=1.8, label=f"Predicted ({year})")
            ax.set_xlabel("Year", fontsize=11)
            ax.set_ylabel("Yield (tonnes/ha)", fontsize=11)
            ax.set_title(f"{selected_crop} — {selected_country}", fontsize=13, fontweight="bold")
            ax.legend()
            ax.grid(axis="y", alpha=0.3)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close()
        else:
            st.info("No historical data for this combination.")

    with col_side:
        st.markdown('<div class="section-header">Input Summary</div>', unsafe_allow_html=True)

        metrics = {
            "🌧 Rainfall": f"{rainfall:.0f} mm",
            "🌡 Temperature": f"{avg_temp:.1f} °C",
            "🧪 Pesticides": f"{pesticides:.1f} t",
            "📅 Year": str(year),
        }
        for label, val in metrics.items():
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{val}</div>
            </div>
            """, unsafe_allow_html=True)

        country_avg = df[df["Area"] == selected_country]["yield_hg_ha"].mean() / 10000
        delta_pct = ((predicted_tonnes - country_avg) / country_avg) * 100
        color = "#2d6a4f" if delta_pct >= 0 else "#d62828"
        arrow = "▲" if delta_pct >= 0 else "▼"
        st.markdown(f"""
        <div class="metric-card" style="border-left-color:{color}">
            <div class="metric-label">vs. {selected_country} average</div>
            <div class="metric-value" style="color:{color}">{arrow} {abs(delta_pct):.1f}%</div>
            <div class="metric-label">Country avg: {country_avg:.2f} t/ha</div>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════
# TAB 2 — EXPLORATORY ANALYSIS
# ══════════════════════════════════════════════════════════════════════
with tab2:
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-header">Top 10 Countries by Avg. Yield</div>', unsafe_allow_html=True)
        top_countries = (
            df.groupby("Area")["yield_hg_ha"]
            .mean()
            .sort_values(ascending=False)
            .head(10) / 10000
        )
        fig, ax = plt.subplots(figsize=(6, 4))
        # FIX: removed [::-1] reversal — invert_yaxis() already handles visual order
        colors_bar = ["#2d6a4f" if c == selected_country else "#95d5b2"
                      for c in top_countries.index]
        top_countries.plot(kind="barh", ax=ax, color=colors_bar)
        ax.set_xlabel("Avg. Yield (t/ha)")
        ax.set_title("Top 10 Countries", fontweight="bold")
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col2:
        st.markdown('<div class="section-header">Top 10 Crops by Avg. Yield</div>', unsafe_allow_html=True)
        top_crops = (
            df.groupby("Item")["yield_hg_ha"]
            .mean()
            .sort_values(ascending=False)
            .head(10) / 10000
        )
        fig, ax = plt.subplots(figsize=(6, 4))
        colors_crop = ["#f4a261" if c == selected_crop else "#f4d1ae"
                       for c in top_crops.index]
        top_crops.plot(kind="barh", ax=ax, color=colors_crop)
        ax.set_xlabel("Avg. Yield (t/ha)")
        ax.set_title("Top 10 Crops", fontweight="bold")
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

    col3, col4 = st.columns(2)

    with col3:
        st.markdown('<div class="section-header">Rainfall vs. Yield</div>', unsafe_allow_html=True)
        sample = df.sample(min(500, len(df)), random_state=42)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(sample["rainfall_mm"], sample["yield_hg_ha"] / 10000,
                   alpha=0.4, color="#2d6a4f", s=20)
        ax.set_xlabel("Rainfall (mm/year)")
        ax.set_ylabel("Yield (t/ha)")
        ax.set_title("Rainfall Effect", fontweight="bold")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col4:
        st.markdown('<div class="section-header">Temperature vs. Yield</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(sample["avg_temp_c"], sample["yield_hg_ha"] / 10000,
                   alpha=0.4, color="#f4a261", s=20)
        ax.set_xlabel("Avg. Temperature (°C)")
        ax.set_ylabel("Yield (t/ha)")
        ax.set_title("Temperature Effect", fontweight="bold")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.markdown('<div class="section-header">Correlation Heatmap</div>', unsafe_allow_html=True)
    corr_cols = ["yield_hg_ha", "rainfall_mm", "pesticides_tonnes", "avg_temp_c", "Year"]
    corr = df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="YlGn", ax=ax, linewidths=0.5)
    ax.set_title("Feature Correlation Matrix", fontweight="bold")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close()


# ══════════════════════════════════════════════════════════════════════
# TAB 3 — MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-header">Model Comparison</div>', unsafe_allow_html=True)

    perf_data = []
    for name, info in model_results.items():
        perf_data.append({
            "Model": name,
            "R² Score": round(info["r2"], 4),
            "RMSE (hg/ha)": round(info["rmse"], 1),
            "MAE (hg/ha)": round(info["mae"], 1),
        })
    perf_df = pd.DataFrame(perf_data).sort_values("R² Score", ascending=False)
    st.dataframe(
        perf_df.style
               .highlight_max(subset=["R² Score"], color="#d8f3dc")
               .highlight_min(subset=["RMSE (hg/ha)", "MAE (hg/ha)"], color="#d8f3dc"),
        use_container_width=True,
        hide_index=True
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-header">Actual vs. Predicted</div>', unsafe_allow_html=True)
        info = selected_model_info
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(info["y_test"] / 10000, info["preds"] / 10000,
                   alpha=0.4, color="#2d6a4f", s=15)
        mn = min(info["y_test"].min(), info["preds"].min()) / 10000
        mx = max(info["y_test"].max(), info["preds"].max()) / 10000
        ax.plot([mn, mx], [mn, mx], "r--", linewidth=1.5, label="Perfect prediction")
        ax.set_xlabel("Actual Yield (t/ha)")
        ax.set_ylabel("Predicted Yield (t/ha)")
        ax.set_title(f"{selected_model_name}", fontweight="bold")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col2:
        st.markdown('<div class="section-header">Residual Distribution</div>', unsafe_allow_html=True)
        residuals = (np.array(info["y_test"]) - np.array(info["preds"])) / 10000
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(residuals, bins=40, color="#95d5b2", edgecolor="white")
        ax.axvline(0, color="#d62828", linestyle="--", linewidth=1.5)
        ax.set_xlabel("Residuals (t/ha)")
        ax.set_ylabel("Frequency")
        ax.set_title("Residual Distribution", fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.markdown('<div class="section-header">R² Score Comparison</div>', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(8, 3))
    names = perf_df["Model"].tolist()
    r2s = perf_df["R² Score"].tolist()
    colors_bar2 = ["#2d6a4f" if n == selected_model_name else "#95d5b2" for n in names]
    ax.barh(names, r2s, color=colors_bar2)
    ax.set_xlabel("R² Score")
    ax.set_xlim(0, 1)
    ax.axvline(0.7, color="#f4a261", linestyle="--", linewidth=1.2, label="0.7 threshold")
    ax.legend()
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close()


# ══════════════════════════════════════════════════════════════════════
# TAB 4 — WHAT-IF ANALYSIS
# ══════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-header">Scenario: How Rainfall Affects Yield</div>', unsafe_allow_html=True)
    st.caption(f"Fixed inputs: {selected_crop} · {selected_country} · {year} · Temp {avg_temp}°C · Pesticides {pesticides}t")

    rain_range = np.linspace(rain_min, rain_max, 80)
    yields_rain = []
    for r in rain_range:
        y = predict_yield(selected_country, selected_crop, year, r, pesticides, avg_temp,
                          selected_model_info, selected_model_name)
        yields_rain.append(y / 10000 if y is not None else 0)

    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.plot(rain_range, yields_rain, color="#2d6a4f", linewidth=2.5)
    ax.axvline(rainfall, color="#f4a261", linestyle="--",
               linewidth=1.5, label=f"Current ({rainfall:.0f}mm)")
    ax.fill_between(rain_range, yields_rain, alpha=0.12, color="#2d6a4f")
    ax.set_xlabel("Rainfall (mm/year)", fontsize=11)
    ax.set_ylabel("Yield (t/ha)", fontsize=11)
    ax.set_title(f"Rainfall Sensitivity — {selected_crop} in {selected_country}", fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close()

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-header">Temperature Sensitivity</div>', unsafe_allow_html=True)
        temp_range = np.linspace(temp_min, temp_max, 60)
        yields_temp = []
        for t in temp_range:
            y = predict_yield(selected_country, selected_crop, year, rainfall, pesticides, t,
                              selected_model_info, selected_model_name)
            yields_temp.append(y / 10000 if y is not None else 0)
        fig, ax = plt.subplots(figsize=(5.5, 3.5))
        ax.plot(temp_range, yields_temp, color="#f4a261", linewidth=2.5)
        ax.axvline(avg_temp, color="#2d6a4f", linestyle="--", linewidth=1.5)
        ax.set_xlabel("Temperature (°C)")
        ax.set_ylabel("Yield (t/ha)")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col2:
        st.markdown('<div class="section-header">Year-on-Year Trend (Forecast)</div>', unsafe_allow_html=True)
        hist_cutoff = int(df["Year"].max())
        year_range = list(range(int(df["Year"].min()), year + 6))
        yields_year = []
        for yr in year_range:
            y = predict_yield(selected_country, selected_crop, yr, rainfall, pesticides, avg_temp,
                              selected_model_info, selected_model_name)
            yields_year.append(y / 10000 if y is not None else 0)

        fig, ax = plt.subplots(figsize=(5.5, 3.5))
        # FIX: use < for historical and >= for forecast so the cutoff year
        # appears only in the forecast line, ensuring a clean joined line
        hist_yrs = [yr for yr in year_range if yr < hist_cutoff]
        hist_vals = [yv for yr, yv in zip(year_range, yields_year) if yr < hist_cutoff]
        fore_yrs = [yr for yr in year_range if yr >= hist_cutoff]
        fore_vals = [yv for yr, yv in zip(year_range, yields_year) if yr >= hist_cutoff]

        ax.plot(hist_yrs, hist_vals, color="#2d6a4f", linewidth=2.2, label="Historical range")
        ax.plot(fore_yrs, fore_vals, color="#f4a261", linewidth=2.2,
                linestyle="--", label="Forecast")
        ax.axvline(hist_cutoff, color="#aaa", linestyle=":", linewidth=1)
        ax.set_xlabel("Year")
        ax.set_ylabel("Yield (t/ha)")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

    # Multi-crop comparison
    st.markdown('<div class="section-header">Multi-Crop Comparison at Current Settings</div>', unsafe_allow_html=True)
    crop_yields = {}
    for crop in sorted(df["Item"].unique()):
        y = predict_yield(selected_country, crop, year, rainfall, pesticides, avg_temp,
                          selected_model_info, selected_model_name)
        if y is not None:
            crop_yields[crop] = y / 10000

    crop_series = pd.Series(crop_yields).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 3.5))
    colors_crop2 = ["#f4a261" if c == selected_crop else "#95d5b2" for c in crop_series.index]
    crop_series.plot(kind="bar", ax=ax, color=colors_crop2)
    ax.set_ylabel("Predicted Yield (t/ha)")
    ax.set_title(f"All Crops — {selected_country} ({year})", fontweight="bold")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close()


# ─── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#aaa; font-size:0.82rem;">
    🌾 Crop Yield Forecast Dashboard &nbsp;|&nbsp;
    Dataset: <a href="https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset" target="_blank">Kaggle Crop Yield Prediction</a>
    &nbsp;|&nbsp; Built with Streamlit + Scikit-learn
</div>
""", unsafe_allow_html=True)