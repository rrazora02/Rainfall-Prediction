import os
import io
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

sns.set_style("whitegrid")

@st.cache_data
def load_dataset(path_candidates=None):
    if path_candidates is None:
        path_candidates = [
            r"C:\Users\ASUS\Desktop\rainfall\Rainfall.csv",  
            "/mnt/data/Rainfall.csv",
            "Rainfall.csv",
            "./Rainfall.csv"
        ]
    for p in path_candidates:
        if p and os.path.exists(p):
            df = pd.read_csv(p)
            return df
    return None

def preprocess_df(df, target_col="Rainfall"):
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset. Found columns: {df.columns.tolist()}")

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if target_col in numeric_cols:
        numeric_cols.remove(target_col)

    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

    for c in numeric_cols:
        df[c] = df[c].fillna(df[c].mean())

    for c in categorical_cols:
        df[c] = df[c].fillna(df[c].mode().iloc[0] if not df[c].mode().empty else "")

    encoders = {}
    for c in categorical_cols:
        le = LabelEncoder()
        df[c] = le.fit_transform(df[c].astype(str))
        encoders[c] = le

    return df, numeric_cols, categorical_cols, encoders

@st.cache_resource(ttl=60 * 60 * 2)
def train_model(df, features, target_col="Rainfall", random_state=42):
    X = df[features]
    y = df[target_col].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state
    )

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=3,
        random_state=random_state,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    results = {
        "model": model,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_pred": y_pred,
        "r2": r2,
        "mae": mae
    }
    return results

st.set_page_config(page_title="Rainfall Prediction App", layout="wide")
st.title("🌦️ Rainfall Prediction — Streamlit ML App")

with st.sidebar:
    st.header("App Controls")
    st.markdown("You can upload your own `Rainfall.csv` or use the default file from your system.")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    st.markdown("---")
    retrain = st.button("🔁 Retrain model")
    st.write("You can also download the trained model below.")

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        st.success("✅ Uploaded CSV loaded successfully.")
    except Exception as e:
        st.error(f"Failed to read uploaded CSV: {e}")
        st.stop()
else:
    df = load_dataset()
    if df is None:
        st.error("❌ No `Rainfall.csv` found. Please upload the file in the sidebar.")
        st.stop()
    else:
        st.success("✅ Loaded dataset from local file path.")

st.markdown("### 📋 Dataset Preview")
st.dataframe(df.head(10))

st.markdown("### 🔎 Dataset Info & Statistics")
st.write("Shape:", df.shape)
st.write(df.describe(include='all').transpose())

TARGET_COL = "Rainfall"
if TARGET_COL not in df.columns:
    st.error(f"Target column '{TARGET_COL}' not found in dataset columns: {df.columns.tolist()}")
    st.stop()

try:
    df_clean, numeric_cols, categorical_cols, encoders = preprocess_df(df, target_col=TARGET_COL)
except Exception as e:
    st.error(f"Preprocessing error: {e}")
    st.stop()

st.write("Numeric features detected:", numeric_cols)
st.write("Categorical features detected:", categorical_cols)

all_feature_cols = numeric_cols + categorical_cols
default_features = all_feature_cols.copy()
st.markdown("### ⚙️ Feature Selection")
selected_features = st.multiselect(
    "Select features to use for training (excluding target)",
    options=all_feature_cols,
    default=default_features
)
if not selected_features:
    st.warning("Please select at least one feature.")
    st.stop()

if retrain:
    st.cache_data.clear()
    st.cache_resource.clear()

with st.spinner("Training model..."):
    results = train_model(df_clean, selected_features, target_col=TARGET_COL)
model = results["model"]

st.success("✅ Model is ready.")
st.markdown("### 📈 Model Evaluation")
st.write(f"R² Score: **{results['r2']:.4f}**")
st.write(f"Mean Absolute Error (MAE): **{results['mae']:.4f}**")

st.markdown("### 📊 Actual vs Predicted")
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].scatter(results["y_test"], results["y_pred"], alpha=0.6)
ax[0].plot([results["y_test"].min(), results["y_test"].max()],
        [results["y_test"].min(), results["y_test"].max()], 'r--')
ax[0].set_xlabel("Actual")
ax[0].set_ylabel("Predicted")
ax[0].set_title("Actual vs Predicted")

residuals = results["y_test"] - results["y_pred"]
ax[1].hist(residuals, bins=30)
ax[1].set_title("Residuals distribution")
ax[1].set_xlabel("Residual (Actual - Predicted)")
st.pyplot(fig)

st.markdown("### 🧠 Feature Importance")
try:
    importances = model.feature_importances_
    fi = pd.Series(importances, index=selected_features).sort_values(ascending=False)
    st.bar_chart(fi)
    st.write(fi.head(10))
except Exception as e:
    st.warning("Could not compute feature importances: " + str(e))

st.markdown("### 🧪 Predict rainfall from custom input")
with st.form(key="predict_form"):
    cols = st.columns(2)
    user_input = {}
    for i, f in enumerate(selected_features):
        if f in numeric_cols:
            col = cols[i % 2]
            min_v = float(df_clean[f].min())
            max_v = float(df_clean[f].max())
            mean_v = float(df_clean[f].mean())
            user_input[f] = col.number_input(
                f"{f}", value=mean_v, min_value=min_v, max_value=max_v,
                step=(max_v - min_v) / 100 if max_v > min_v else 1.0
            )
        else:
            col = cols[i % 2]
            le = encoders.get(f)
            if le is not None:
                options = list(le.classes_)
                choice = col.selectbox(f"{f}", options=options, index=0)
                encoded = le.transform([str(choice)])[0]
                user_input[f] = int(encoded)
            else:
                user_input[f] = col.text_input(f"{f}", value="")

    submit = st.form_submit_button("Predict Rainfall")
    if submit:
        input_df = pd.DataFrame([user_input])
        input_df = input_df[selected_features]
        pred = model.predict(input_df)[0]
        st.success(f"🌧 Predicted rainfall: **{pred:.3f}** (same units as dataset)")

st.markdown("### 💾 Download Trained Model")
if st.button("Export model & encoders"):
    joblib.dump({"model": model, "encoders": encoders, "features": selected_features}, "rainfall_app_artifacts.pkl")
    with open("rainfall_app_artifacts.pkl", "rb") as f:
        bytes_data = f.read()
    st.download_button(
        "Download Model (.pkl)",
        data=bytes_data,
        file_name="rainfall_app_artifacts.pkl",
        mime="application/octet-stream"
    )

st.markdown("---")
st.info("Tip: You can replace the CSV file at the local path to update predictions and retrain the model.")
