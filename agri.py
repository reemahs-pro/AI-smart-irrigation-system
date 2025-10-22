# smart_irrigation_app.py
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

st.set_page_config(page_title="AI Smart Irrigation System", layout="wide")
st.title("💧 AI Smart Irrigation System")

# -------------------------
# 1. Simulated Sensor Input
# -------------------------
st.sidebar.header("Sensor Inputs / Weather Data")
soil_moisture = st.sidebar.slider("Soil Moisture (%)", 0, 100, 40)
temperature = st.sidebar.slider("Temperature (°C)", 10, 45, 28)
humidity = st.sidebar.slider("Humidity (%)", 0, 100, 60)
rainfall_last_week = st.sidebar.slider("Rainfall Last Week (mm)", 0, 100, 20)

crop_type = st.sidebar.selectbox(
    "Select Crop Type",
    ["Wheat", "Rice", "Maize", "Sugarcane", "Vegetables"]
)

# -------------------------
# 2. Historical / Sample Data for ML Model
# -------------------------
# Features: [soil_moisture, temperature, humidity, rainfall_last_week]
# Target: water_required (liters per acre)
data = {
    'soil_moisture':[20,30,40,50,60,70,30,40,50,60],
    'temperature':[25,30,28,32,27,29,31,26,30,28],
    'humidity':[50,60,55,65,60,70,58,62,65,67],
    'rainfall':[10,20,15,25,12,18,22,14,19,21],
    'water_required':[8000,7000,6000,5000,4000,3000,6800,5800,4800,3800]
}
df = pd.DataFrame(data)

X = df[['soil_moisture', 'temperature', 'humidity', 'rainfall']]
y = df['water_required']

# -------------------------
# 3. Train Regression Model
# -------------------------
model = LinearRegression()
model.fit(X, y)

# -------------------------
# 4. Predict Water Requirement
# -------------------------
input_features = np.array([[soil_moisture, temperature, humidity, rainfall_last_week]])
predicted_water = model.predict(input_features)[0]

st.subheader("💧 Predicted Water Requirement")
st.success(f"{predicted_water:.0f} liters per acre")

# -------------------------
# 5. Suggest Irrigation Schedule
# -------------------------
def irrigation_schedule(predicted_liters):
    if predicted_liters > 6000:
        return "High: Irrigate daily 1-2 hours in morning/evening"
    elif predicted_liters > 4000:
        return "Medium: Irrigate every 2 days 1 hour"
    else:
        return "Low: Irrigate 2-3 times a week"

schedule = irrigation_schedule(predicted_water)
st.subheader("🗓️ Recommended Irrigation Schedule")
st.info(schedule)

# -------------------------
# 6. Visualizations
# -------------------------
st.subheader("📊 Water Requirement Trend (Simulated Historical Data)")
fig, ax = plt.subplots()
ax.plot(df['soil_moisture'], df['water_required'], marker='o', label='Water vs Soil Moisture')
ax.set_xlabel("Soil Moisture (%)")
ax.set_ylabel("Water Required (liters per acre)")
ax.set_title(f"Water Requirement Trend for {crop_type}")
ax.legend()
st.pyplot(fig)

st.subheader("⚙️ Optimize Water Usage")
st.write("""
This AI system helps optimize irrigation by:
- Reducing water wastage
- Improving crop yield
- Providing real-time recommendations based on sensor data
""")
