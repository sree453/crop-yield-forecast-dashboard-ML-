# 🌾 Crop Yield Forecast Dashboard

A Streamlit app that predicts agricultural crop yield using regression models.

## Project Structure

```
crop_yield_app/
│
├── app.py               ← Main Streamlit application
├── requirements.txt     ← Python dependencies
├── yield_df.csv         ← Dataset (download from Kaggle — see below)
└── README.md
```

## Setup Instructions

### 1. Download the Dataset
- Go to: https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset
- Download `yield_df.csv`
- Place it in the same folder as `app.py`

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the App
```bash
streamlit run app.py
```

## Features

| Tab | What it does |
|-----|--------------|
| 🔮 Prediction | Predict yield from sidebar inputs; show historical trend |
| 📊 EDA | Top countries/crops, scatter plots, correlation heatmap |
| 📈 Model Performance | Compare Linear, Ridge, Lasso, Polynomial; residual plots |
| 🔄 What-If Analysis | Sensitivity curves for rainfall, temperature, year, multi-crop |

## Models Used

- **Linear Regression** — baseline
- **Ridge Regression** — L2 regularization (alpha=1.0)
- **Lasso Regression** — L1 regularization, sparse features
- **Polynomial Regression (degree=2)** — captures non-linear effects (rainfall curve)

## Target Variable
`hg/ha_yield` — yield in hectograms per hectare  
Converted to **tonnes/hectare** (÷ 10,000) for display.

## Input Features
| Feature | Description |
|---------|-------------|
| Area | Country name (label-encoded) |
| Item | Crop type (label-encoded) |
| Year | 1994–2013 (+ forecasts) |
| rainfall_mm | Annual rainfall in mm |
| pesticides_tonnes | Pesticide use in tonnes |
| avg_temp_c | Average temperature in °C |

## Deploy to Streamlit Cloud
1. Push this folder to a GitHub repository
2. Go to https://streamlit.io/cloud → New App
3. Point to your repo and set `app.py` as the main file
4. Make sure `yield_df.csv` is committed to the repo

## Note on Demo Mode
If `yield_df.csv` is not found, the app runs on synthetic data automatically,
so you can explore all features before downloading the real dataset.