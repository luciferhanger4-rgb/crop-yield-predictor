import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Crop Yield Predictor", page_icon="🌾")

@st.cache_resource
def load_files():
    model = joblib.load("crop_yield_rf.pkl")
    columns = joblib.load("model_columns.pkl")
    options = joblib.load("options.pkl")
    return model, columns, options

model, columns, options = load_files()

st.title("🌾 Weather Impact Crop Yield Predictor")
st.write("Mulk, fasal aur mausam ki values daalo, model yield ka andaza batayega.")

area = st.selectbox("Country (Area)", options["areas"])
item = st.selectbox("Crop (Item)", options["items"])

col1, col2, col3 = st.columns(3)
rain = col1.number_input("Rainfall (mm/year)", min_value=0.0, value=1000.0, step=50.0)
temp = col2.number_input("Avg Temperature (°C)", min_value=-10.0, max_value=50.0, value=25.0, step=0.5)
pest = col3.number_input("Pesticides (tonnes)", min_value=0.0, value=1500.0, step=100.0)

if st.button("Predict Yield"):
    row = pd.DataFrame(0, index=[0], columns=columns)
    row["average_rain_fall_mm_per_year"] = rain
    row["avg_temp"] = temp
    row["pesticides_tonnes"] = pest
    row["Area_" + area] = 1
    row["Item_" + item] = 1

    pred = float(model.predict(row)[0])
    st.success(f"Predicted yield: {pred:,.0f} hg/ha")
    st.info(f"Yani lagbhag {pred / 10000:.2f} tonnes per hectare")

st.caption("Model: Random Forest | Test R² about 0.915 (years 2009-2013). "
           "Rain aur temperature saalana average hain, is liye andaza rough hai.")
