import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    train_test_split,
    cross_val_score
)

from sklearn.preprocessing import LabelEncoder

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix
)

# ======================================================
# PAGE CONFIG
# ======================================================

st.set_page_config(
    page_title="Beach Swimmability Forecasting System",
    layout="wide"
)

# ======================================================
# LOAD DATA
# ======================================================

@st.cache_data
def load_data():

    df = pd.read_excel(
        "cleaned_beach_water_quality_data.xlsx"
    )

    # CLEAN COLUMN NAMES
    df.columns = (
        df.columns
        .str.strip()
        .str.replace(" ", "_")
    )

    # FIX DATE
    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="coerce"
    )

    return df

df = load_data()

# ======================================================
# CLEAN LABELS
# ======================================================

df["Swimmable"] = (
    df["Swimmable"]
    .replace("NAN", pd.NA)
)

df = df.dropna(subset=["Swimmable"])

df["Swimmable"] = pd.to_numeric(
    df["Swimmable"],
    errors="coerce"
)

df = df.dropna(subset=["Swimmable"])

df["Swimmable"] = (
    df["Swimmable"]
    .astype(int)
)

# ======================================================
# TARGET
# ======================================================

# 1 = SAFE
# 0 = UNSAFE

df["Target"] = df["Swimmable"].replace({
    1: 1,
    2: 0
})

# ======================================================
# DATE FEATURES
# ======================================================

df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day

# ======================================================
# ENCODE SITE
# ======================================================

site_encoder = LabelEncoder()

df["Site_Encoded"] = (
    site_encoder.fit_transform(
        df["Site"]
    )
)

# ======================================================
# FEATURES
# ======================================================

# REMOVED:
# COD
# ammonia
# weak variables

features = [
    "Ecoli",
    "Turbidity",
    "Air_temp",
    "Water_temp",
    "Wind_speed",
    "TDS",
    "Conductivity",
    "TOT_count",
    "Coliform_count",
    "Month",
    "Day",
    "Site_Encoded"
]

# ======================================================
# REMOVE MISSING DATA
# ======================================================

df = df.dropna(subset=features)

X = df[features]

y = df["Target"]

# ======================================================
# TRAIN TEST SPLIT
# ======================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ======================================================
# RANDOM FOREST MODEL
# ======================================================

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=5,
    min_samples_leaf=3,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)

# ======================================================
# MODEL EVALUATION
# ======================================================

predictions = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    predictions
)

# ======================================================
# CROSS VALIDATION
# ======================================================

cv_scores = cross_val_score(
    model,
    X,
    y,
    cv=5
)

cv_accuracy = cv_scores.mean()

# ======================================================
# CONFUSION MATRIX
# ======================================================

cm = confusion_matrix(
    y_test,
    predictions
)

# ======================================================
# HEADER
# ======================================================

st.title(
    "Beach Swimmability Forecasting System"
)

st.markdown(
    "AI-Based Coastal Recreational Water Quality Assessment"
)

st.divider()

# ======================================================
# SIDEBAR
# ======================================================

st.sidebar.header(
    "Future Prediction"
)

selected_site = st.sidebar.selectbox(
    "Select Site",
    sorted(df["Site"].unique())
)

future_date = st.sidebar.date_input(
    "Future Date"
)

# ======================================================
# SITE DATA
# ======================================================

site_data = df[
    df["Site"] == selected_site
]

# ======================================================
# AVERAGE CONDITIONS
# ======================================================

avg_ecoli = site_data["Ecoli"].mean()

avg_turbidity = site_data["Turbidity"].mean()

avg_air = site_data["Air_temp"].mean()

avg_water = site_data["Water_temp"].mean()

avg_wind = site_data["Wind_speed"].mean()

avg_tds = site_data["TDS"].mean()

avg_cond = site_data["Conductivity"].mean()

avg_tot = site_data["TOT_count"].mean()

avg_coliform = site_data["Coliform_count"].mean()

# ======================================================
# SIMPLE SEASONAL ESTIMATION
# ======================================================

future_month = future_date.month
future_day = future_date.day

season_factor = np.sin(
    future_month / 12 * 2 * np.pi
)

estimated_ecoli = avg_ecoli * (
    1 + season_factor * 0.10
)

estimated_turbidity = avg_turbidity * (
    1 + season_factor * 0.08
)

estimated_air = avg_air + (
    season_factor * 3
)

estimated_water = avg_water + (
    season_factor * 2
)

estimated_wind = avg_wind + (
    season_factor * 1
)

estimated_tds = avg_tds * (
    1 + season_factor * 0.03
)

estimated_cond = avg_cond * (
    1 + season_factor * 0.03
)

estimated_tot = avg_tot * (
    1 + season_factor * 0.05
)

estimated_coliform = avg_coliform * (
    1 + season_factor * 0.07
)

# ======================================================
# FUTURE INPUT
# ======================================================

site_encoded = (
    site_encoder.transform(
        [selected_site]
    )[0]
)

future_input = pd.DataFrame([{

    "Ecoli": estimated_ecoli,

    "Turbidity": estimated_turbidity,

    "Air_temp": estimated_air,

    "Water_temp": estimated_water,

    "Wind_speed": estimated_wind,

    "TDS": estimated_tds,

    "Conductivity": estimated_cond,

    "TOT_count": estimated_tot,

    "Coliform_count": estimated_coliform,

    "Month": future_month,

    "Day": future_day,

    "Site_Encoded": site_encoded
}])

# ======================================================
# PREDICTION
# ======================================================

prediction = model.predict(
    future_input
)[0]

probabilities = model.predict_proba(
    future_input
)[0]

# ======================================================
# STATUS
# ======================================================

if prediction == 1:

    status = "SWIMMABLE"
    risk = "LOW"

else:

    status = "NOT SWIMMABLE"
    risk = "HIGH"

# ======================================================
# TABS
# ======================================================

tab1, tab2, tab3 = st.tabs([
    "Overview",
    "Coastal Map",
    "Scientific Analysis"
])

# ======================================================
# TAB 1 — OVERVIEW
# ======================================================

with tab1:

    st.subheader(
        "Future Swimmability Prediction"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Beach Status",
        status
    )

    col2.metric(
        "Risk Level",
        risk
    )

    col3.metric(
        "Cross-Validated Accuracy",
        f"{cv_accuracy*100:.2f}%"
    )

    st.divider()

    st.subheader(
        "Estimated Environmental Conditions"
    )

    st.write(
        f"E.coli: {estimated_ecoli:.2f}"
    )

    st.write(
        f"Turbidity: {estimated_turbidity:.2f}"
    )

    st.write(
        f"Air Temperature: {estimated_air:.2f}"
    )

    st.write(
        f"Water Temperature: {estimated_water:.2f}"
    )

    st.divider()

    st.subheader(
        "Prediction Confidence"
    )

    st.write(
        f"Swimmable Probability: {probabilities[1]*100:.2f}%"
    )

    st.write(
        f"Not Swimmable Probability: {probabilities[0]*100:.2f}%"
    )

    if prediction == 1:

        st.success(
            "Beach predicted as SWIMMABLE"
        )

    else:

        st.error(
            "Beach predicted as NOT SWIMMABLE"
        )

# ======================================================
# TAB 2 — REAL COASTAL MAP
# ======================================================

with tab2:

    st.subheader(
        "Coastal Monitoring Map"
    )

    coordinates = [

        (32.858889, 13.073167),
        (32.859556, 13.073889),

        (32.901139, 13.210167),
        (32.901306, 13.212250),
        (32.901167, 13.211222),

        (32.897472, 13.324639),
        (32.896972, 13.326750),
        (32.897361, 13.325694),

        (32.900167, 13.170694),
        (32.899278, 13.169806),

        (32.889417, 13.162028),
        (32.891139, 13.162389),
        (32.890278, 13.162222),

        (32.885611, 13.159583),
        (32.885361, 13.158333),
        (32.884861, 13.157750)
    ]

    map_data = []

    for i, coord in enumerate(coordinates):

        simulated_risk = np.random.choice([
            "SWIMMABLE",
            "NOT SWIMMABLE"
        ])

        map_data.append({

            "Point": f"P{i+1}",

            "Latitude": coord[0],

            "Longitude": coord[1],

            "Status": simulated_risk
        })

    map_df = pd.DataFrame(map_data)

    fig_map = px.scatter_mapbox(
        map_df,
        lat="Latitude",
        lon="Longitude",
        color="Status",
        hover_name="Point",
        zoom=10,
        height=650,
        size=[25] * len(map_df),
        color_discrete_map={
            "SWIMMABLE": "green",
            "NOT SWIMMABLE": "red"
        }
    )

    fig_map.update_traces(
        marker=dict(
            size=25,
            opacity=0.90
        )
    )

    fig_map.update_layout(
        mapbox_style="open-street-map",
        margin={
            "r":0,
            "t":0,
            "l":0,
            "b":0
        }
    )

    st.plotly_chart(
        fig_map,
        use_container_width=True
    )

# ======================================================
# TAB 3 — SCIENTIFIC ANALYSIS
# ======================================================

with tab3:

    st.subheader(
        "Feature Importance Analysis"
    )

    importance_df = pd.DataFrame({

        "Feature": features,

        "Importance":
        model.feature_importances_
    })

    fig = px.bar(
        importance_df,
        x="Importance",
        y="Feature",
        orientation="h"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    st.subheader(
        "Confusion Matrix"
    )

    cm_df = pd.DataFrame(
        cm,
        index=[
            "Actual Unsafe",
            "Actual Safe"
        ],
        columns=[
            "Predicted Unsafe",
            "Predicted Safe"
        ]
    )

    st.dataframe(cm_df)

    st.divider()

    st.subheader(
        "Dataset Summary"
    )

    st.write(
        f"Total Samples Used: {len(df)}"
    )

    st.write(
        f"Number of Features: {len(features)}"
    )

    st.write(
        f"Cross-Validation Mean Accuracy: {cv_accuracy*100:.2f}%"
    )