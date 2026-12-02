"""
Streamlit demo for the CIVE70111 coursework - Task 5 (v2).

Run it from the repository root:

    streamlit run src/app.py

Adds a CSV upload mode to the original slider-based demo: a user can either
set a single set of environmental conditions with sliders, or upload a CSV of
many rows (e.g. a day of sensor readings) and get batch predictions plus
explanatory plots, for either saved Task 2 model
(models/power_model_plant1.joblib / plant2.joblib).

The feature engineering and model details below are hard-coded to match
notebooks/02-task2-power-forecasting.ipynb and the Task 2 results exactly
(Polynomial + Ridge, feature set C: IRRADIATION, AMBIENT_TEMPERATURE,
MODULE_TEMPERATURE, HOUR_SIN, HOUR_COS, plus powers 2..degree of the first
three). If the models are retrained with a different feature set or degree,
update PLANT_CONFIG below to match.
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

PLANTS = {"Plant 1": "plant1", "Plant 2": "plant2"}

# Columns that get powers 2..degree added (IRRADIATION^2, IRRADIATION^3, ...).
POWER_COLS = ["IRRADIATION", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE"]
CSV_REQUIRED_COLS = ["IRRADIATION", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE"]

# Hard-coded per-plant model details, taken from the Task 2 results
# (notebooks/02-task2-power-forecasting.ipynb). Both models use Polynomial +
# Ridge regression on feature set C, but with a different polynomial degree
# and alpha. The `features` list is the exact column order the fitted model
# expects.
PLANT_CONFIG = {
    "plant1": {
        "model_name": "Polynomial + Ridge",
        "degree": 3,
        "alpha": 1,
        "feature_set": "C",
        "trained_on": "15 May - 12 June 2020 (train + validation)",
        "test_RMSE": 49.1,
        "test_MAE": 29.4,
        "features": [
            "IRRADIATION",
            "AMBIENT_TEMPERATURE",
            "MODULE_TEMPERATURE",
            "HOUR_SIN",
            "HOUR_COS",
            "IRRADIATION^2",
            "IRRADIATION^3",
            "AMBIENT_TEMPERATURE^2",
            "AMBIENT_TEMPERATURE^3",
            "MODULE_TEMPERATURE^2",
            "MODULE_TEMPERATURE^3",
        ],
    },
    "plant2": {
        "model_name": "Polynomial + Ridge",
        "degree": 2,
        "alpha": 0.01,
        "feature_set": "C",
        "trained_on": "15 May - 12 June 2020 (train + validation)",
        "test_RMSE": 122.4,
        "test_MAE": 54.4,
        "features": [
            "IRRADIATION",
            "AMBIENT_TEMPERATURE",
            "MODULE_TEMPERATURE",
            "HOUR_SIN",
            "HOUR_COS",
            "IRRADIATION^2",
            "AMBIENT_TEMPERATURE^2",
            "MODULE_TEMPERATURE^2",
        ],
    },
}


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

@st.cache_resource
def _load_file(path, modified):
    # `modified` is part of the cache key, so a retrained model is reloaded.
    return joblib.load(path)


def load_model(plant):
    """Load models/power_model_<plant>.joblib, or None if missing."""
    path = MODELS_DIR / f"power_model_{plant}.joblib"
    if path.exists():
        return _load_file(str(path), path.stat().st_mtime)
    return None


# ---------------------------------------------------------------------------
# Feature engineering (hard-coded to match Task 2's notebook exactly)
# ---------------------------------------------------------------------------

def _hour_sin_cos(hour):
    hour_sin = np.sin(2 * np.pi * hour / 24)
    hour_cos = np.cos(2 * np.pi * hour / 24)
    return hour_sin, hour_cos


def build_features(irradiation, ambient, module, hour, degree, feature_order):
    """Build a one-row DataFrame matching the model's expected feature columns."""
    hour_sin, hour_cos = _hour_sin_cos(hour)

    values = {
        "IRRADIATION": irradiation,
        "AMBIENT_TEMPERATURE": ambient,
        "MODULE_TEMPERATURE": module,
        "HOUR_SIN": hour_sin,
        "HOUR_COS": hour_cos,
    }
    for name in POWER_COLS:
        for k in range(2, degree + 1):
            values[f"{name}^{k}"] = values[name] ** k

    return pd.DataFrame([{col: values[col] for col in feature_order}])


def build_features_batch(df, degree, feature_order):
    """Vectorised version of build_features for a DataFrame of rows.

    Expects df to already have IRRADIATION, AMBIENT_TEMPERATURE,
    MODULE_TEMPERATURE and HOUR columns.
    """
    hour_sin, hour_cos = _hour_sin_cos(df["HOUR"].to_numpy())

    values = {
        "IRRADIATION": df["IRRADIATION"].to_numpy(dtype=float),
        "AMBIENT_TEMPERATURE": df["AMBIENT_TEMPERATURE"].to_numpy(dtype=float),
        "MODULE_TEMPERATURE": df["MODULE_TEMPERATURE"].to_numpy(dtype=float),
        "HOUR_SIN": hour_sin,
        "HOUR_COS": hour_cos,
    }
    for name in POWER_COLS:
        for k in range(2, degree + 1):
            values[f"{name}^{k}"] = values[name] ** k

    return pd.DataFrame({col: values[col] for col in feature_order})


def predict_power(model, irradiation, ambient, module, hour, degree, feature_order):
    """Predict DC power, applying the daytime rule from the model metadata:
    0 when IRRADIATION is 0, and negatives clipped to 0.
    """
    irradiation_arr = np.atleast_1d(irradiation)
    X = pd.concat(
        [
            build_features(irr, ambient, module, hour, degree, feature_order)
            for irr in irradiation_arr
        ],
        ignore_index=True,
    )
    preds = model.predict(X)
    preds = np.where(irradiation_arr <= 0, 0.0, preds)
    preds = np.clip(preds, 0, None)
    return preds if len(preds) > 1 else float(preds[0])


def predict_power_batch(model, df, degree, feature_order):
    """Predict DC power for a whole DataFrame, applying the same daytime rule."""
    X = build_features_batch(df, degree, feature_order)
    preds = model.predict(X)
    preds = np.where(df["IRRADIATION"].to_numpy(dtype=float) <= 0, 0.0, preds)
    preds = np.clip(preds, 0, None)
    return preds


# ---------------------------------------------------------------------------
# CSV handling
# ---------------------------------------------------------------------------

def prepare_uploaded_df(raw_df):
    """Validate an uploaded CSV and derive the HOUR column.

    Returns (clean_df, warnings) or raises ValueError with a user-facing
    message if required columns are missing.
    """
    df = raw_df.copy()
    df.columns = [c.strip().upper() for c in df.columns]

    missing = [c for c in CSV_REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(
            "The CSV is missing required column(s): "
            f"{', '.join(missing)}. Required columns are: "
            f"{', '.join(CSV_REQUIRED_COLS)}. Optionally include DATE_TIME "
            "(to derive hour of day) and DC_POWER (actual values, for comparison)."
        )

    warnings = []

    # Derive HOUR from DATE_TIME if present, else from an explicit HOUR
    # column, else assume midday for every row.
    if "DATE_TIME" in df.columns:
        parsed = pd.to_datetime(df["DATE_TIME"], errors="coerce", dayfirst=True)
        if parsed.isna().any():
            warnings.append(
                f"{parsed.isna().sum()} row(s) had an unparseable DATE_TIME and "
                "were dropped."
            )
        df["_TIMESTAMP"] = parsed
        df["HOUR"] = parsed.dt.hour + parsed.dt.minute / 60
        df = df.loc[parsed.notna()].reset_index(drop=True)
    elif "HOUR" in df.columns:
        df["HOUR"] = pd.to_numeric(df["HOUR"], errors="coerce")
        df["_TIMESTAMP"] = None
    else:
        df["HOUR"] = 12.0
        df["_TIMESTAMP"] = None
        warnings.append(
            "No DATE_TIME or HOUR column found - assuming midday (hour = 12) "
            "for every row."
        )

    for col in CSV_REQUIRED_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    n_before = len(df)
    df = df.dropna(subset=CSV_REQUIRED_COLS + ["HOUR"]).reset_index(drop=True)
    n_dropped = n_before - len(df)
    if n_dropped:
        warnings.append(
            f"{n_dropped} row(s) had missing/non-numeric values and were dropped."
        )

    if df.empty:
        raise ValueError("No usable rows remained after cleaning the CSV.")

    return df, warnings


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

st.set_page_config(page_title="Solar power demo", layout="wide")
st.title("☀️ Solar power forecasting demo")
st.caption(
    "Task 5 - interactive demo of the Task 2 DC power models "
    "(Polynomial features + Ridge regression, one model per plant)."
)

with st.sidebar:
    st.header("Inputs")
    plant_label = st.selectbox("Plant", list(PLANTS))
    plant = PLANTS[plant_label]
    mode = st.radio("Input mode", ["Sliders", "Upload CSV"])

power_model = load_model(plant)
config = PLANT_CONFIG[plant]

if power_model is None:
    st.error(
        f"Could not find models/power_model_{plant}.joblib. Make sure the "
        "file is in the models/ directory."
    )
    st.stop()

degree = config["degree"]
feature_order = config["features"]

with st.sidebar:
    with st.expander("Model details"):
        st.markdown(
            f"""
- **Model**: {config['model_name']} (degree {degree}, alpha {config['alpha']})
- **Feature set**: {config['feature_set']}
- **Trained on**: {config['trained_on']}
- **Test RMSE**: {config['test_RMSE']} kW
- **Test MAE**: {config['test_MAE']} kW
"""
        )

# =============================================================================
# Mode 1: Sliders (single prediction)
# =============================================================================

if mode == "Sliders":
    with st.sidebar:
        irradiation = st.slider("Irradiation", 0.0, 1.2, 0.6, 0.01)
        ambient = st.slider("Ambient temperature (°C)", 15.0, 40.0, 27.0, 0.5)
        module = st.slider("Module temperature (°C)", 15.0, 70.0, 45.0, 0.5)
        hour = st.slider("Hour of day", 0.0, 23.75, 12.0, 0.25)

    inputs_display = build_features(irradiation, ambient, module, hour, degree, feature_order)
    prediction = predict_power(power_model, irradiation, ambient, module, hour, degree, feature_order)

    left, right = st.columns(2)

    with left:
        st.subheader("Predicted DC power")
        st.metric(f"{plant_label} - DC power per inverter (kW)", f"{prediction:,.0f}")
        st.caption(
            "Prediction is forced to 0 kW when irradiation is 0, and clipped at 0, "
            "matching how the model was trained on daytime-only data (see note in "
            "the model metadata)."
        )

        st.markdown("**Inputs fed to the model**")
        st.dataframe(inputs_display.T.rename(columns={0: "value"}), use_container_width=True)

    with right:
        st.subheader("Response to irradiation")
        irr_sweep = np.linspace(0, 1.2, 100)
        preds_sweep = predict_power(power_model, irr_sweep, ambient, module, hour, degree, feature_order)

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(irr_sweep, preds_sweep, label="model")
        ax.scatter([irradiation], [prediction], color="black", zorder=3, label="current input")
        ax.set_xlabel("Irradiation")
        ax.set_ylabel("Predicted DC power (kW)")
        ax.legend()
        st.pyplot(fig)
        st.caption("Ambient/module temperature and hour are held at the slider values.")

    st.subheader("Predicted daily profile")
    hour_sweep = np.linspace(0, 23.75, 96)
    preds_hourly = predict_power(power_model, irradiation, ambient, module, hour_sweep, degree, feature_order)

    fig2, ax2 = plt.subplots(figsize=(10, 3.5))
    ax2.plot(hour_sweep, preds_hourly, label="model")
    ax2.scatter([hour], [prediction], color="black", zorder=3, label="current input")
    ax2.set_xlabel("Hour of day")
    ax2.set_ylabel("Predicted DC power (kW)")
    ax2.set_xticks(range(0, 25, 2))
    ax2.legend()
    st.pyplot(fig2)
    st.caption(
        "Shows how the predicted power would change through the day if irradiation "
        "and temperature stayed fixed at the slider values - illustrating the "
        "HOUR_SIN/HOUR_COS cyclical features used by the model, rather than a "
        "realistic forecast (irradiation naturally varies with hour too)."
    )

# =============================================================================
# Mode 2: Upload CSV (batch predictions)
# =============================================================================

else:
    st.subheader(f"Batch predictions for {plant_label}")
    st.markdown(
        "Upload a CSV with columns **IRRADIATION**, **AMBIENT_TEMPERATURE**, "
        "**MODULE_TEMPERATURE** (same units as the training data). Optionally "
        "include **DATE_TIME** (to derive hour of day and plot a time series) "
        "and **DC_POWER** (actual values, to compare against the prediction)."
    )

    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded_file is None:
        st.info("Waiting for a CSV file to be uploaded.")
        st.stop()

    try:
        raw_df = pd.read_csv(uploaded_file)
        clean_df, warnings = prepare_uploaded_df(raw_df)
    except ValueError as e:
        st.error(str(e))
        st.stop()
    except Exception:
        st.error("Could not read this file as a CSV. Please check the format.")
        st.stop()

    for w in warnings:
        st.warning(w)

    preds = predict_power_batch(power_model, clean_df, degree, feature_order)
    clean_df["PREDICTED_DC_POWER"] = preds

    has_actual = "DC_POWER" in clean_df.columns
    if has_actual:
        clean_df["DC_POWER"] = pd.to_numeric(clean_df["DC_POWER"], errors="coerce")
        clean_df["RESIDUAL"] = clean_df["DC_POWER"] - clean_df["PREDICTED_DC_POWER"]

    st.success(f"Generated predictions for {len(clean_df)} row(s).")

    # --- Summary metrics -----------------------------------------------------
    cols = st.columns(4 if has_actual else 2)
    cols[0].metric("Rows", f"{len(clean_df):,}")
    cols[1].metric("Mean predicted DC power (kW)", f"{clean_df['PREDICTED_DC_POWER'].mean():,.0f}")
    if has_actual:
        valid = clean_df.dropna(subset=["DC_POWER"])
        if not valid.empty:
            rmse = float(np.sqrt(np.mean((valid["DC_POWER"] - valid["PREDICTED_DC_POWER"]) ** 2)))
            mae = float(np.mean(np.abs(valid["DC_POWER"] - valid["PREDICTED_DC_POWER"])))
            cols[2].metric("RMSE vs actual (kW)", f"{rmse:,.1f}")
            cols[3].metric("MAE vs actual (kW)", f"{mae:,.1f}")

    # --- Results table + download ---------------------------------------------
    st.markdown("**Results**")
    display_cols = [c for c in clean_df.columns if c != "_TIMESTAMP"]
    st.dataframe(clean_df[display_cols], use_container_width=True)
    st.download_button(
        "Download predictions as CSV",
        clean_df[display_cols].to_csv(index=False).encode("utf-8"),
        file_name=f"predictions_{plant}.csv",
        mime="text/csv",
    )

    # --- Plot 1: predicted (and actual) vs irradiation ------------------------
    left, right = st.columns(2)

    with left:
        st.markdown("**Predicted DC power vs irradiation**")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(clean_df["IRRADIATION"], clean_df["PREDICTED_DC_POWER"], s=12, label="predicted", alpha=0.7)
        if has_actual:
            ax.scatter(clean_df["IRRADIATION"], clean_df["DC_POWER"], s=12, label="actual", alpha=0.5, color="orange")
        ax.set_xlabel("Irradiation")
        ax.set_ylabel("DC power (kW)")
        ax.legend()
        st.pyplot(fig)

    # --- Plot 2: time series (if DATE_TIME available) or index --------------
    with right:
        has_time = clean_df["_TIMESTAMP"].notna().all() if "_TIMESTAMP" in clean_df else False
        x = clean_df["_TIMESTAMP"] if has_time else clean_df.index
        st.markdown("**Predicted DC power over time**" if has_time else "**Predicted DC power by row**")
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        ax2.plot(x, clean_df["PREDICTED_DC_POWER"], label="predicted")
        if has_actual:
            ax2.plot(x, clean_df["DC_POWER"], label="actual", alpha=0.7)
        ax2.set_xlabel("Time" if has_time else "Row")
        ax2.set_ylabel("DC power (kW)")
        ax2.legend()
        fig2.autofmt_xdate()
        st.pyplot(fig2)

    # --- Plot 3: residuals (only if actual values were provided) -------------
    if has_actual:
        st.markdown("**Residuals (actual − predicted)**")
        fig3, ax3 = plt.subplots(figsize=(10, 3.5))
        ax3.axhline(0, color="black", linewidth=0.8)
        ax3.scatter(range(len(clean_df)), clean_df["RESIDUAL"], s=10, alpha=0.7)
        ax3.set_xlabel("Row")
        ax3.set_ylabel("Residual (kW)")
        st.pyplot(fig3)
        st.caption(
            "Positive residuals mean the actual power exceeded the prediction; "
            "negative means the model over-predicted."
        )
