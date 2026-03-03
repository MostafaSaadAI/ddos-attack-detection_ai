# ============================================
# 🚨 DDoS Detection System - Final Version
# ============================================

import streamlit as st
import pickle
import numpy as np
import pandas as pd

# ============================================
# Load Model (Cached)
# ============================================

@st.cache_resource
def load_model():
    return pickle.load(open("model.pkl", "rb"))

model = load_model()

# ============================================
# Page Configuration
# ============================================

st.set_page_config(
    page_title="🚨 DDoS Detection System",
    layout="wide"
)

st.title("🚨 DDoS Detection System")

# ============================================
# Feature List (IMPORTANT: Must Match Training)
# ============================================

feature_names = [
    'Bwd Packet Length Mean',
    'Packet Length Mean',
    'Fwd Packet Length Mean',
    'Total Length of Fwd Packets',
    'Bwd IAT Total',
    'Destination Port',
    'URG Flag Count',
    'min_seg_size_forward',
    'Down/Up Ratio',
    'PSH Flag Count'
]

# ============================================
# Tabs
# ============================================

tab1, tab2 = st.tabs(["🔍 Single Prediction", "📁 Batch Prediction CSV"])

# ==========================================================
# 🔍 TAB 1 — Single Prediction
# ==========================================================

with tab1:

    st.subheader("Enter values manually")

    col1, col2 = st.columns(2)

    with col1:
        f1 = st.number_input(feature_names[0], value=0.0)
        f2 = st.number_input(feature_names[1], value=0.0)
        f3 = st.number_input(feature_names[2], value=0.0)
        f4 = st.number_input(feature_names[3], value=0)
        f5 = st.number_input(feature_names[4], value=0)

    with col2:
        f6 = st.number_input(feature_names[5], value=0)
        f7 = st.number_input(feature_names[6], value=0)
        f8 = st.number_input(feature_names[7], value=0)
        f9 = st.number_input(feature_names[8], value=0)
        f10 = st.number_input(feature_names[9], value=0)

    if st.button("🚀 Predict", use_container_width=True):

        input_data = np.array([[f1,f2,f3,f4,f5,f6,f7,f8,f9,f10]])

        prediction = model.predict(input_data)[0]

        # Try to get probability (if supported)
        try:
            proba = model.predict_proba(input_data)[0]
            confidence = np.max(proba) * 100
        except:
            confidence = None

        if prediction == 1:
            st.error("⚠️ DDoS Attack Detected")
        else:
            st.success("✅ Normal Traffic")

        if confidence:
            st.info(f"🎯 Confidence: {confidence:.2f}%")

# ==========================================================
# 📁 TAB 2 — CSV Batch Prediction
# ==========================================================

with tab2:

    st.subheader("Upload CSV file for batch prediction")

    st.info("⚠️ The file must contain the exact same column names")

    uploaded_file = st.file_uploader("Choose CSV file", type="csv")

    if uploaded_file is not None:

        try:
            df = pd.read_csv(uploaded_file)

            # Check missing columns
            missing = [col for col in feature_names if col not in df.columns]

            if missing:
                st.error(f"❌ Missing columns: {missing}")
            else:

                X = df[feature_names].copy()

                # Convert to numeric
                for col in feature_names:
                    X[col] = pd.to_numeric(X[col], errors='coerce')

                if X.isnull().any().any():
                    st.error("❌ Non-numeric values found in file")
                else:

                    st.success("✅ File is valid for processing")

                    st.subheader("📊 Data Preview")
                    st.dataframe(X.head())

                    if st.button("🚀 Predict All", use_container_width=True):

                        with st.spinner("Analyzing data..."):

                            predictions = model.predict(X)

                            # Add results
                            df["Prediction"] = np.where(
                                predictions == 1,
                                "⚠️ DDoS Attack",
                                "✅ Normal"
                            )

                            # Statistics
                            total = len(df)
                            attack_count = int(np.sum(predictions == 1))
                            normal_count = total - attack_count

                            st.subheader("📈 Statistics")

                            col1, col2, col3 = st.columns(3)

                            col1.metric("Total Records", total)
                            col2.metric("DDoS Attacks", attack_count)
                            col3.metric("Normal Traffic", normal_count)

                            st.subheader("📋 Detailed Results")
                            st.dataframe(df)

                            # Download button
                            csv = df.to_csv(index=False)

                            st.download_button(
                                "📥 Download Results",
                                csv,
                                "ddos_predictions.csv",
                                "text/csv",
                                use_container_width=True
                            )

        except Exception as e:
            st.error(f"❌ Error occurred: {e}")

# ============================================
# Footer
# ============================================

st.markdown("---")
st.caption("Model: scikit-learn | Features: 10 | Version 2.0")