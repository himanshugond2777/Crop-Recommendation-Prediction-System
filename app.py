import streamlit as st
import pandas as pd
import joblib

# Page Configuration
st.set_page_config(
    page_title="Crop Recommendation System",
    page_icon="🌱",
    layout="wide"
)

# Load Model
@st.cache_resource
def load_models():
    model = joblib.load("crop_model.pkl")
    encoder = joblib.load("crop_encoder.pkl")
    return model, encoder

model, encoder = load_models()

# Header
st.title("🌾 Smart Crop Recommendation System")

st.markdown("""
This system recommends the **best crop** based on:

- 🌱 Soil Nutrients (N, P, K)
- 🌡 Temperature
- 💧 Humidity
- ⚗ Soil pH
- 🌧 Rainfall
""")

st.divider()

# Sidebar
st.sidebar.header("🌿 Enter Soil Details")

N = st.sidebar.number_input("Nitrogen (N)", 0, 150, 90)

P = st.sidebar.number_input("Phosphorus (P)", 0, 150, 42)

K = st.sidebar.number_input("Potassium (K)", 0, 250, 43)

temperature = st.sidebar.number_input(
    "Temperature (°C)",
    min_value=0.0,
    max_value=50.0,
    value=25.0,
    step=1.0,
    format="%.1f"
)

humidity = st.sidebar.number_input(
    "Humidity (%)",
    min_value=0.0,
    max_value=100.0,
    value=80.0,
    step=1.0,
    format="%.1f"
)

ph = st.sidebar.number_input(
    "Soil pH",
    min_value=0.0,
    max_value=14.0,
    value=6.5,
    step=0.1,
    format="%.1f"
)

rainfall = st.sidebar.number_input(
    "Rainfall (mm)",
    min_value=0.0,
    max_value=500.0,
    value=200.0,
    step=1.0,
    format="%.1f"
)

# Display Inputs
st.subheader("📋 Input Summary")

col1, col2 = st.columns(2)

with col1:
    st.metric("Nitrogen", N)
    st.metric("Phosphorus", P)
    st.metric("Potassium", K)
    st.metric("Temperature", temperature)

with col2:
    st.metric("Humidity", humidity)
    st.metric("Soil pH", ph)
    st.metric("Rainfall", rainfall)

# DataFrame
sample = pd.DataFrame({

    "N":[N],
    "P":[P],
    "K":[K],
    "temperature":[temperature],
    "humidity":[humidity],
    "ph":[ph],
    "rainfall":[rainfall]

})

# Prediction
if st.button("🌾 Recommend Crop", use_container_width=True):

    prediction = model.predict(sample)

    probability = model.predict_proba(sample)

    crop = encoder.inverse_transform(prediction)[0]

    confidence = probability.max()*100

    st.divider()

    st.success("✅ Recommendation Generated Successfully")

    st.subheader("🌾 Recommended Crop")

    st.markdown(f"# 🌱 {crop.upper()}")

    st.subheader("📊 Confidence")

    st.progress(int(confidence))

    st.write(f"### {confidence:.2f}%")

    st.info(
        f"""
        Recommended Crop : **{crop}**

        Confidence : **{confidence:.2f}%**
        """
    )

    st.subheader("📄 Input Data")

    st.dataframe(sample, use_container_width=True)

    st.balloons()
