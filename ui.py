# =========================
# 1. IMPORTS
# =========================
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt


# =========================
# 2. LOAD MODEL
# =========================
data = pickle.load(open("model.pkl", "rb"))

model = data["model"]
columns = data["columns"]
scaler = data["scaler"]
visibility_map = data["visibility_map"]
target_log = data["target_log"]


# =========================
# 3. PAGE CONFIG
# =========================
st.set_page_config(page_title="Retail Sales Predictor", layout="wide")

# Optional: control max width (better UI)
st.markdown("""
    <style>
    .main {
        max-width: 1100px;
        margin: auto;
    }
    </style>
""", unsafe_allow_html=True)

st.title("🛒 Retail Sales Prediction Dashboard")


# =========================
# 4. INPUT GRID (3x3)
# =========================
st.subheader("Enter Product Details")

col1, col2, col3 = st.columns(3)

with col1:
    item_mrp = st.number_input("Item MRP", 0.0, value=100.0)
    outlet_size = st.selectbox("Outlet Size", ["Small", "Medium", "High"])
    item_type = st.selectbox("Item Type", ["Perishables", "Non-Perishables"])

with col2:
    item_visibility = st.slider("Item Visibility", 0.0, 1.0, 0.1)
    location_type = st.selectbox("Location Type", ["Tier 1", "Tier 2", "Tier 3", "Missing"])
    fat_content = st.selectbox("Fat Content", ["Low Fat", "Regular"])

with col3:
    item_weight = st.number_input("Item Weight", 0.0, value=10.0)
    outlet_year = st.slider("Outlet Establishment Year", 1985, 2025, 2000)
    outlet_identifier = st.selectbox("Outlet Category", ["High", "Medium", "Low"])


# =========================
# 5. FEATURE ENGINEERING
# =========================
outlet_age = 2026 - outlet_year

mean_vis = visibility_map.get(item_type, 1)
visibility_ratio = item_visibility / mean_vis


# =========================
# 6. CREATE INPUT DATA
# =========================
input_dict = {
    "Item_MRP": item_mrp,
    "Item_Visibility": item_visibility,
    "Item_Weight": item_weight,
    "Outlet_Establishment_Year": outlet_year,
    "Outlet_Age": outlet_age,
    "Visibility_MeanRatio": visibility_ratio
}

input_df = pd.DataFrame([input_dict])

cat_df = pd.DataFrame({
    "Outlet_Size": [outlet_size],
    "Outlet_Location_Type": [location_type],
    "Outlet_Type": ["Supermarket Type1"],  # default
    "Item_Fat_Content": [fat_content],
    "Item_Type": [item_type],
    "Outlet_Identifier": [outlet_identifier]
})

cat_df = pd.get_dummies(cat_df, drop_first=True)

final_df = pd.concat([input_df, cat_df], axis=1)


# =========================
# 7. COLUMN ALIGNMENT
# =========================
for col in columns:
    if col not in final_df:
        final_df[col] = 0

final_df = final_df[columns]


# =========================
# 8. SCALING
# =========================
final_scaled = scaler.transform(final_df)


# =========================
# 9. BUTTON
# =========================
if st.button("🚀 Predict Sales"):

    prediction = model.predict(final_scaled)[0]

    if target_log:
        prediction = np.expm1(prediction)

    st.success(f"💰 Estimated Sales: ₹ {round(prediction, 2)}")

    # =========================
    # 10. ANALYSIS (SINGLE CENTER COLUMN)
    # =========================
    st.subheader("📊 Analysis")

    left, center, right = st.columns([2,1,2])

    with center:

        # ---------- FEATURE IMPORTANCE ----------
        st.markdown("### 📊 Feature Importance")

        importance = pd.Series(model.feature_importances_, index=columns)
        top_features = importance.sort_values(ascending=False).head(10)

        fig, ax = plt.subplots(figsize=(5,4))
        top_features.plot(kind='barh', ax=ax)
        ax.set_title("Top 10 Features")

        st.pyplot(fig, use_container_width=False)

        st.markdown("---")

        # ---------- MRP vs SALES ----------
        st.markdown("### 📈 MRP vs Predicted Sales")

        mrp_range = np.linspace(10, 300, 50)
        preds = []

        for val in mrp_range:
            temp_df = final_df.copy()
            temp_df["Item_MRP"] = val

            temp_scaled = scaler.transform(temp_df)
            pred = model.predict(temp_scaled)[0]

            if target_log:
                pred = np.expm1(pred)

            preds.append(pred)

        fig2, ax2 = plt.subplots(figsize=(5,4))
        ax2.plot(mrp_range, preds)
        ax2.set_xlabel("Item MRP")
        ax2.set_ylabel("Predicted Sales")
        ax2.set_title("MRP vs Sales")

        st.pyplot(fig2, use_container_width=False)


# =========================
# FOOTER
# =========================
st.markdown("---")