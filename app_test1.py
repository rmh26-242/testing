"""
Streamlit demo for the CIVE70111 coursework - Task 5.

Run it from the repository root:

    streamlit run src/app.py

Loads the Task 2 "Polynomial + Ridge" models (models/power_model_plant1.joblib
and models/power_model_plant2.joblib). The feature engineering and model
details below are hard-coded to match notebooks/02-task2-power-forecasting.ipynb
and the Task 2 results exactly (Polynomial + Ridge, feature set C:
IRRADIATION, AMBIENT_TEMPERATURE, MODULE_TEMPERATURE, HOUR_SIN, HOUR_COS,
plus powers 2..degree of the first three). If the models are retrained with
a different feature set or degree, update PLANT_CONFIG below to match.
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
# Feature engineering (hard-coded to match notebooks/02-task2-power-forecasting.ipynb)
# ---------------------------------------------------------------------------

def build_features(irradiation, ambient, module, hour, degree, feature_order):
    """Build a one-row DataFrame matching the model's expected feature columns.

    Base features: IRRADIATION, AMBIENT_TEMPERATURE, MODULE_TEMPERATURE,
    HOUR_SIN, HOUR_COS. For IRRADIATION / AMBIENT_TEMPERATURE /
    MODULE_TEMPERATURE, powers 2..degree are added as "NAME^k" columns.
    """
    hour_sin = np.sin(2 * np.pi * hour / 24)
    hour_cos = np.cos(2 * np.pi * hour / 24)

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

    irradiation = st.slider("Irradiation", 0.0, 1.2, 0.6, 0.01)
    ambient = st.slider("Ambient temperature (°C)", 15.0, 40.0, 27.0, 0.5)
    module = st.slider("Module temperature (°C)", 15.0, 70.0, 45.0, 0.5)
    hour = st.slider("Hour of day", 0.0, 23.75, 12.0, 0.25)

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

inputs_display = build_features(irradiation, ambient, module, hour, degree, feature_order)
prediction = predict_power(power_model, irradiation, ambient, module, hour, degree, feature_order)

# --- Prediction -------------------------------------------------------------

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

# --- Plot 1: response to irradiation ----------------------------------------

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

# --- Plot 2: response to hour of day ----------------------------------------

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
