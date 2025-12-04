import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from io import BytesIO
import sys

st.set_page_config(page_title="Solar Power Prediction", layout="wide")

#Load Artifacts
rf = joblib.load("rf_model.pkl")
scaler = joblib.load("scaler.pkl")
config = joblib.load("model_config.pkl")

feature_cols = config["feature_cols"]
target_name = config["target"]

# UI Header
st.title("Solar Power Prediction — Random Forest Model")
st.write("Used pretrained model + scaler (no retraining). Simple, fast, elegant!")

st.success("Model Loaded Successfully!")
st.write(f"**Target Variable:** `{target_name}`")
st.write(f"**Features Used ({len(feature_cols)}):**")
st.write(feature_cols)

st.markdown("---")

# SECTION 1 — Feature Importance Plot

# SECTION — Random Forest Model Visualizations
st.subheader("Random Forest Model Visualizations (Compact)")

# A helper function to make ALL plots tiny and screen-fit
def show_small_fig(fig):
    st.pyplot(fig, use_container_width=False)

# 1. Compact Feature Importance Plot
st.write("### Feature Importance (Random Forest)")

fig1, ax1 = plt.subplots(figsize=(4, 2))  
importances = rf.feature_importances_
indices = np.argsort(importances)

ax1.barh(np.array(feature_cols)[indices], importances[indices], color="teal")
ax1.set_xlabel("Score", fontsize=6)
ax1.set_title("Feature Importance", fontsize=8)
ax1.tick_params(axis='both', labelsize=5)

fig1.tight_layout(pad=0.5)
show_small_fig(fig1)

st.markdown("---")

# 2. Top 5 Features
st.write("### Top 5 Important Features")

top_n = 5
sorted_idx = np.argsort(importances)[::-1][:top_n]

fig2, ax2 = plt.subplots(figsize=(4, 2.8))
ax2.bar(range(top_n), importances[sorted_idx], color="orange")
ax2.set_xticks(range(top_n))
ax2.set_xticklabels(np.array(feature_cols)[sorted_idx], rotation=45, fontsize=6)
ax2.set_ylabel("Score", fontsize=6)
ax2.set_title("Top 5 Importance", fontsize=8)

fig2.tight_layout(pad=0.5)
show_small_fig(fig2)

st.markdown("---")


# 3. Tree Depth Distribution — Compact
st.write("### Tree Depth Distribution")
st.caption("Shows how deep each decision tree is inside the Random Forest.")

tree_depths = [estimator.tree_.max_depth for estimator in rf.estimators_]

fig3, ax3 = plt.subplots(figsize=(6,2.5))
ax3.hist(tree_depths, bins=8, color='purple', edgecolor='black')
ax3.set_title("Depth Distribution", fontsize=8)
ax3.set_xlabel("Depth", fontsize=6)
ax3.set_ylabel("Count", fontsize=6)
ax3.tick_params(axis='both', labelsize=6)

fig3.tight_layout(pad=0.5)
show_small_fig(fig3)

st.markdown("---")


# 4. Node Count per Tree — Compact
st.write("### Number of Nodes per Tree")
st.caption("Shows the structural complexity of each decision tree.")

node_counts = [estimator.tree_.node_count for estimator in rf.estimators_]

fig4, ax4 = plt.subplots(figsize=(12,5))
ax4.plot(node_counts, marker='o', linestyle='-', color='green', markersize=3)
ax4.set_title("Nodes Per Tree", fontsize=14)
ax4.set_xlabel("Tree Index", fontsize=12)
ax4.set_ylabel("Nodes", fontsize=12)
plt.tight_layout()
st.pyplot(fig4)

st.markdown("---")

# SINGLE ROW PREDICTION:
# -------- Single-row prediction (form) --------
st.subheader(" Single-row Prediction")

with st.form("single_predict_form"):
    inputs = {col: st.number_input(col, value=0.0) for col in feature_cols}
    submitted = st.form_submit_button("Predict")

if submitted:
    row = pd.DataFrame([inputs], columns=feature_cols)
    row_scaled = scaler.transform(row)
    pred = rf.predict(row_scaled)[0]

    st.success(f"Predicted `{target_name}` = **{pred:.4f}**")


    # =====================================================

    # Pie chart of user inputs (scaled down)
    st.subheader("User Input Breakdown (Pie Chart)")

    fig_pie, ax_pie = plt.subplots(figsize=(3.5, 3.5))  # small pie chart
    
    values = np.array(list(inputs.values()))
    
    # Handle case where all values are zero
    if np.sum(values) == 0:
        values = np.ones_like(values)

    ax_pie.pie(values, labels=feature_cols, autopct='%1.1f%%', textprops={'fontsize': 6})
    ax_pie.set_title("Feature Contribution (Input Values)", fontsize=10)
    
    st.pyplot(fig_pie)

st.markdown("---")


# SECTION 3 — Batch Prediction
st.subheader("Batch Prediction (CSV Upload)")

batch_file = st.file_uploader("Upload a CSV file", type=["csv"], key="batch")

def csv_to_bytes(df):
    return df.to_csv(index=False).encode()

if batch_file:
    qdf = pd.read_csv(batch_file)

    # Ensure all required columns exist
    for col in feature_cols:
        if col not in qdf.columns:
            qdf[col] = 0.0

    qX = qdf[feature_cols]
    qX_scaled = scaler.transform(qX)
    preds = rf.predict(qX_scaled)

    qdf["Prediction"] = preds

    st.dataframe(qdf.head())

    # --- Visualization: Prediction Distribution ---
    st.subheader("Prediction Distribution")
    fig4, ax4 = plt.subplots(figsize=(7, 4))
    ax4.hist(preds, bins=20, color='orange', edgecolor='black')
    ax4.set_title("Distribution of Predictions")
    ax4.set_xlabel("Predicted Values")
    ax4.set_ylabel("Frequency")
    st.pyplot(fig4)

    st.download_button(
        label="Download Predictions",
        data=csv_to_bytes(qdf),
        file_name="predictions.csv",
        mime="text/csv"
    )

st.markdown("---")
st.info("Model deployed locally using Streamlit — fast and production-ready.")
