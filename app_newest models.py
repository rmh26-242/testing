"""
Streamlit demo for the CIVE70111 coursework - Task 5.

Run it from the repository root:

    streamlit run src/app.py

Loads the saved Task 2 model for each plant (models/power_model_plant1.joblib
and models/power_model_plant2.joblib) plus the small JSON file saved next to
each one (models/power_model_plant1.json, models/power_model_plant2.json).

Why read the JSON instead of hard-coding the model details in this file?
The two plants don't necessarily use the same kind of model - Task 2 keeps
whichever model had the lowest validation error for each plant, and that can
change when the notebook is re-run (e.g. Plant 1 is currently a Polynomial +
Ridge pipeline with 11 feature columns, while Plant 2 is currently a Random
Forest using only the 5 raw columns, no polynomial terms). The JSON file
records exactly which columns the saved model expects, in the right order,
and the polynomial degree (1 means "no extra power columns"). Building the
inputs from that JSON means this app keeps working even if a plant's model
type changes again - nothing in this file needs to be edited.
"""

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# This section sets up constants used throughout the rest of the app: where
# the saved models live, how the two plants map to filenames, and which raw
# columns can have polynomial terms added to them.

# Path to the models/ folder, worked out relative to this file so the app
# finds it regardless of the working directory it's launched from.
# __file__ = .../src/app.py -> .parent = src/ -> .parent.parent = repo root.
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

# Maps the human-readable label shown in the dropdown to the internal key
# used in filenames ("models/power_model_plant1.joblib" etc.).
PLANTS = {"Plant 1": "plant1", "Plant 2": "plant2"}

# The three raw environmental columns that may get polynomial terms added
# (e.g. IRRADIATION^2, IRRADIATION^3). HOUR_SIN/HOUR_COS are never expanded
# this way - they always stay as single columns. How many powers (if any)
# get added to each of these is read from each model's JSON file below.
POWER_COLS = ["IRRADIATION", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE"]


# ---------------------------------------------------------------------------
# Loading the model and its metadata
# ---------------------------------------------------------------------------
# Two files per plant: the fitted scikit-learn model/pipeline (.joblib), and
# a small .json file describing it (model type, parameters, exact feature
# columns and order, test scores).

@st.cache_resource
def _load_file(path, modified):
    # st.cache_resource means joblib.load only actually runs once per unique
    # (path, modified) pair - Streamlit reruns this script top-to-bottom on
    # every slider move, so without caching the model would be re-read from
    # disk on every single interaction, which is slow.
    # `modified` (the file's last-modified time) is included in the cache key
    # purely so that if you retrain and overwrite the .joblib file, Streamlit
    # notices the change and loads the new version instead of reusing the
    # stale cached one.
    return joblib.load(path)


def load_model(plant):
    """Load models/power_model_<plant>.joblib, or None if it does not exist."""
    path = MODELS_DIR / f"power_model_{plant}.joblib"
    if path.exists():
        return _load_file(str(path), path.stat().st_mtime)
    return None


def load_metadata(plant):
    """Load models/power_model_<plant>.json, or None if it does not exist."""
    path = MODELS_DIR / f"power_model_{plant}.json"
    if path.exists():
        return json.loads(path.read_text())
    return None


def add_power_features(df, degree):
    """Add IRRADIATION^2.., AMBIENT_TEMPERATURE^2.., MODULE_TEMPERATURE^2..
    columns up to `degree`, matching how the Task 2 models were trained.
    If degree is 1 (e.g. a tree-based model with no polynomial terms), this
    adds nothing and df is returned unchanged."""
    # For each base column (irradiation, ambient temp, module temp), add one
    # new column per power from 2 up to `degree`. E.g. for degree=3 this adds
    # IRRADIATION^2 and IRRADIATION^3 (the original IRRADIATION column, i.e.
    # power 1, is already in df from where this is called). For degree=1 the
    # range is empty, so no columns are added - this is how the Random
    # Forest model (no polynomial terms) is handled with the same function.
    for name in POWER_COLS:
        for k in range(2, degree + 1):
            df[f"{name}^{k}"] = df[name] ** k
    return df


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
# Basic page setup: browser tab title, "wide" layout so the two columns used
# further down (prediction + plot) sit side by side, and the main heading.

st.set_page_config(page_title="Solar power demo", layout="wide")
st.title("Solar power forecasting demo")

# Optional collapsible section explaining the model itself - purely
# informational, has no effect on the prediction. Collapsed by default
# (st.expander) so it doesn't get in the way of actually using the app.
with st.expander("How the model works"):
    st.markdown(
        """
Each plant has its own best-performing model from Task 2 - whichever model
type had the lowest validation error for that plant. That is not necessarily
the same model type for both plants, and can change if the models are
retrained (see **Model details** in the sidebar for what is currently loaded
for the selected plant).

Both model types use the same five raw inputs: irradiation, ambient
temperature, module temperature, and hour of day (encoded as $\\sin$/$\\cos$
of the hour so that, e.g., 11pm and midnight are treated as numerically
close instead of far apart).

- A **Polynomial Features + Ridge Regression** model is a linear regression
  ($\\hat{y} = \\mathbf{w}^\\top \\mathbf{x} + b$) fitted not on the raw
  inputs directly, but on an expanded set of features that also includes
  their squares (and cubes, for Plant 1 currently). This lets a linear model
  capture curved relationships, such as power output saturating at high
  irradiation instead of rising in a straight line. Ridge regression adds a
  penalty on the size of the model's coefficients, which shrinks them
  towards zero and helps prevent overfitting to noise in the training data.
- A **Random Forest** model instead averages many decision trees, each
  splitting on the raw inputs directly (no squared/cubed columns needed) -
  it can capture non-linear relationships without any manual feature
  expansion.

The model was trained on 15-minute interval data from Task 2 and evaluated
on a held-out test period for each plant (see **Model details** in the
sidebar for the test RMSE/MAE).
"""
    )

with st.sidebar:
    st.header("Inputs")
    # Dropdown shows the friendly label ("Plant 1"); `plant` becomes the
    # internal key ("plant1") used to look up the model file and config.
    plant_label = st.selectbox("Plant", list(PLANTS))
    plant = PLANTS[plant_label]

    # Sliders for the three physical environmental inputs the model was
    # trained on. Ranges/defaults are chosen to roughly span the values seen
    # in the Task 2 training data, so the model isn't asked to extrapolate
    # far beyond what it has learned from.
    irradiation = st.slider("Irradiation", 0.0, 1.2, 0.6, 0.01)
    ambient = st.slider("Ambient temperature (°C)", 15.0, 40.0, 27.0, 0.5)
    module = st.slider("Module temperature (°C)", 15.0, 70.0, 45.0, 0.5)
    # The model also uses time of day (HOUR_SIN/HOUR_COS), see below.
    hour = st.slider("Hour of day", 0.0, 23.75, 12.0, 0.25)

# Load the fitted model and its metadata for the selected plant.
power_model = load_model(plant)
meta = load_metadata(plant)

# Guard clause: if either file is missing (e.g. wrong filename, wrong
# folder), show a clear error instead of crashing further down with a
# confusing traceback, and st.stop() halts execution of the rest of the
# script immediately.
if power_model is None or meta is None:
    st.error(
        f"Could not find models/power_model_{plant}.joblib and/or "
        f"models/power_model_{plant}.json. Make sure both files are in the "
        "models/ directory."
    )
    st.stop()

# Small informational panel in the sidebar showing which model type is
# behind the current plant's predictions and how well it did on the Task 2
# test set, so a viewer can judge how much to trust the number shown.
# model/params/test scores are all read from the JSON rather than hard-coded,
# so this stays correct even if a plant's model type changes.
with st.sidebar:
    with st.expander("Model details"):
        params_str = ", ".join(f"{k}={v}" for k, v in meta["params"].items())
        st.markdown(
            f"- **Model**: {meta['model']} ({params_str})\n"
            f"- **Test RMSE**: {meta['test_RMSE']} kW\n"
            f"- **Test MAE**: {meta['test_MAE']} kW"
        )

# --- Build the model inputs -------------------------------------------------
# Base features plus the cyclical hour-of-day encoding the model was trained
# on, then the polynomial power columns (if any). meta["features"] gives the
# exact column names and order the saved model expects.

# One-row DataFrame holding the current slider values. HOUR_SIN/HOUR_COS
# convert the 0-24 hour value into two coordinates on a circle, so hour 23.9
# and hour 0.1 end up numerically close together (unlike the raw hour number,
# where they'd be treated as almost 24 apart).
inputs = pd.DataFrame([{
    "IRRADIATION": irradiation,
    "AMBIENT_TEMPERATURE": ambient,
    "MODULE_TEMPERATURE": module,
    "HOUR_SIN": np.sin(2 * np.pi * hour / 24),
    "HOUR_COS": np.cos(2 * np.pi * hour / 24),
}])
# Add the IRRADIATION^2 etc. columns (degree from the JSON - 1 means none get
# added), then reorder the columns to exactly match meta["features"], which
# is the column order the saved model was fitted on.
inputs = add_power_features(inputs, meta["degree"])[meta["features"]]

# --- Prediction -------------------------------------------------------------
# Two side-by-side panels: the predicted power number on the left, and the
# explanatory plot on the right (st.columns(2) splits the page in half).

left, right = st.columns(2)

with left:
    st.subheader("Predicted DC power")
    # Night-time rule: no irradiation means no power, regardless of what the
    # model predicts; otherwise clip any small negative prediction to 0.
    # Both rules are physical sanity checks the model itself doesn't
    # guarantee, since it's just fitting a curve/trees and can produce small
    # negative or nonzero values right at the edges of its training range.
    prediction = 0.0 if irradiation <= 0 else max(0.0, float(power_model.predict(inputs)[0]))
    # st.metric displays a single big number with a label - the headline
    # result of the app.
    st.metric(f"{plant_label} - DC power per inverter (kW)", f"{prediction:,.0f}")

    # --- Inputs fed to the model ---------------------------------------
    # Simplest possible way to show the viewer exactly what went into
    # predict(): just display the one-row `inputs` DataFrame already built
    # above (base values + HOUR_SIN/HOUR_COS + any polynomial power
    # columns), in the same column order the model used.
    st.caption("Inputs fed to the model:")
    st.dataframe(inputs)

# --- How the prediction responds to irradiation -----------------------------
# This is one of the two "explanatory plots" required by Task 5: it shows how
# the model's prediction changes as irradiation varies, with everything else
# held fixed at the current slider values, so the viewer can see the shape
# of the learned relationship rather than just one number.

with right:
    st.subheader("Response to irradiation")
    # Build 100 synthetic rows that sweep IRRADIATION from 0 to 1.2 while
    # ambient temperature, module temperature and hour stay fixed at
    # whatever the sliders are currently set to.
    sweep = pd.DataFrame({
        "IRRADIATION": np.linspace(0, 1.2, 100),
        "AMBIENT_TEMPERATURE": ambient,
        "MODULE_TEMPERATURE": module,
        "HOUR_SIN": np.sin(2 * np.pi * hour / 24),
        "HOUR_COS": np.cos(2 * np.pi * hour / 24),
    })
    # Same feature engineering and column-ordering as for the single
    # prediction above, applied to all 100 rows at once.
    sweep = add_power_features(sweep, meta["degree"])[meta["features"]]
    # Predict for all 100 rows in one call, then apply the same physical
    # sanity rules as the single prediction (clip negatives to 0, force 0
    # power wherever irradiation is 0).
    sweep_preds = np.clip(power_model.predict(sweep), 0, None)
    sweep_preds[sweep["IRRADIATION"].to_numpy() <= 0] = 0.0

    # Line plot of the swept curve, with a black dot marking where the
    # current irradiation slider sits on that curve - makes it easy to see
    # how moving the irradiation slider would change the prediction without
    # actually moving it. For Plant 1 (Ridge) this curve is smooth, since it
    # comes from a polynomial formula; for Plant 2 (Random Forest) it can
    # look more "stepped", since a forest predicts by averaging many
    # decision-tree splits rather than evaluating a smooth equation.
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(sweep["IRRADIATION"], sweep_preds, label="model")
    ax.scatter([irradiation], [prediction], color="black", zorder=3, label="current input")
    ax.set_xlabel("Irradiation")
    ax.set_ylabel("Predicted DC power (kW)")
    ax.legend()
    st.pyplot(fig)
    st.caption("Temperature and hour of day are held at the slider values while irradiation varies.")

# --- How the prediction responds to hour of day ------------------------------
# The second explanatory plot: shows the model's prediction across a full day
# (0-24h) with irradiation and temperature held fixed at the slider values,
# isolating the effect of the HOUR_SIN/HOUR_COS features on their own. This
# is not a realistic forecast of a real day (irradiation would naturally
# rise and fall with the sun too) - it's purely to show what the time-of-day
# part of the model has learned.

st.subheader("Response to hour of day")
hour_sweep = pd.DataFrame({
    "IRRADIATION": irradiation,
    "AMBIENT_TEMPERATURE": ambient,
    "MODULE_TEMPERATURE": module,
    "HOUR_SIN": np.sin(2 * np.pi * np.linspace(0, 24, 100) / 24),
    "HOUR_COS": np.cos(2 * np.pi * np.linspace(0, 24, 100) / 24),
})
hour_sweep = add_power_features(hour_sweep, meta["degree"])[meta["features"]]
hour_preds = np.clip(power_model.predict(hour_sweep), 0, None)
if irradiation <= 0:
    hour_preds[:] = 0.0

fig2, ax2 = plt.subplots(figsize=(6, 3))
ax2.plot(np.linspace(0, 24, 100), hour_preds, label="model")
ax2.scatter([hour], [prediction], color="black", zorder=3, label="current input")
ax2.set_xlabel("Hour of day")
ax2.set_ylabel("Predicted DC power (kW)")
ax2.legend()
st.pyplot(fig2)
st.caption("Irradiation and temperature are held at the slider values while hour of day varies.")
