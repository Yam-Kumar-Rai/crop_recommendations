import streamlit as st
import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

# Set page config for aesthetics
st.set_page_config(
    page_title="Agricultural Prediction Model",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a better UI look
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    h1 {
        color: #2e7d32;
    }
    .stButton>button {
        background-color: #2e7d32;
        color: white;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: bold;
        border: none;
        width: 100%;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        background-color: #1b5e20;
        box-shadow: 0 4px 8px rgba(0,0,0,0.1);
    }
    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        text-align: center;
        margin-bottom: 20px;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    """Load the trained stacking model."""
    try:
        return joblib.load('stacking_model.pkl')
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

model = load_model()

# Dictionary mapping crop classes to actual crop names
# Note: You can modify this dictionary to match your exact dataset classes
CROP_MAPPING = {
    0: "Wheat", 
    1: "Corn", 
    2: "Rice", 
    3: "Barley", 
    4: "Soybean", 
    5: "Cotton", 
    6: "Sugarcane", 
    7: "Tomato", 
    8: "Potato", 
    9: "Sunflower"
}

st.title("🌾 Agricultural Prediction System")
st.markdown("### Enter the environmental and soil parameters to get an AI-powered prediction.")
st.write("---")

# Layout creation
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("🌍 Environmental Conditions")
    temperature = st.number_input("Temperature (°C)", value=25.0, help="Average temperature")
    humidity = st.number_input("Humidity (%)", value=50.0, help="Relative humidity")
    season = st.selectbox("Season", ["Autumn", "Spring", "Summer", "Winter"], index=2)

with col2:
    st.subheader("🌱 Soil Composition")
    soil_ph = st.number_input("Soil pH", value=6.5, help="pH level of the soil (1-14)")
    soil_type = st.selectbox("Soil Type", ["Clay", "Loamy", "Peaty", "Saline", "Sandy"], index=1)

with col3:
    st.subheader("🧪 Nutrients")
    n = st.number_input("Nitrogen (N) Content", value=50.0)
    p = st.number_input("Phosphorus (P) Content", value=50.0)
    k = st.number_input("Potassium (K) Content", value=50.0)

# Process Inputs to match the expected features of the model
season_cols = {
    'Season_Autumn': 1 if season == "Autumn" else 0,
    'Season_Spring': 1 if season == "Spring" else 0,
    'Season_Summer': 1 if season == "Summer" else 0,
    'Season_Winter': 1 if season == "Winter" else 0
}

soil_type_cols = {
    'Soil_Type_Clay': 1 if soil_type == "Clay" else 0,
    'Soil_Type_Loamy': 1 if soil_type == "Loamy" else 0,
    'Soil_Type_Peaty': 1 if soil_type == "Peaty" else 0,
    'Soil_Type_Saline': 1 if soil_type == "Saline" else 0,
    'Soil_Type_Sandy': 1 if soil_type == "Sandy" else 0
}

input_data = pd.DataFrame([{
    'Soil_pH': soil_ph,
    'Temperature': temperature,
    'Humidity': humidity,
    'Wind_Speed': 10.0,    # Hardcoded (removed from UI)
    'N': n,
    'P': p,
    'K': k,
    'Crop_Yield': 10.0,    # Hardcoded (removed from UI)
    'Soil_Quality': 5.0,   # Hardcoded (removed from UI)
    **season_cols,
    **soil_type_cols
}])

st.write("---")

# Prediction Trigger
col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
with col_btn2:
    if st.button("🔮 Predict Now"):
        if model is not None:
            with st.spinner('Analyzing patterns...'):
                prediction = model.predict(input_data)
                
                # If the model has probabilistic outputs, let's display the top 4
                if hasattr(model, 'predict_proba'):
                    probabilities = model.predict_proba(input_data)[0]
                    
                    class_names = [CROP_MAPPING.get(c, f"Class {c}") for c in model.classes_]
                    prob_df = pd.DataFrame({
                        'Crop': class_names,
                        'Probability': probabilities * 100
                    }).sort_values(by='Probability', ascending=False)
                    
                    top_crops = prob_df.head(4)
                    
                    st.markdown("<h3 style='text-align: center;'>🏆 Top 4 Recommended Crops</h3>", unsafe_allow_html=True)
                    cols = st.columns(4)
                    for i, (idx, row) in enumerate(top_crops.iterrows()):
                        with cols[i]:
                            st.markdown(f"""
                                <div class="metric-card" style="padding: 15px;">
                                    <h3 style="color: #2e7d32; margin: 0;">#{i+1} {row['Crop']}</h3>
                                    <p style="color: #666; font-size: 1.2em; margin: 5px 0 0 0; font-weight: bold;">
                                        {row['Probability']:.1f}% 
                                    </p>
                                </div>
                            """, unsafe_allow_html=True)
                            
                    st.write("---")
                    st.subheader("Confidence Scores (All Crops)")
                    st.bar_chart(prob_df.set_index('Crop'), y='Probability', color="#4caf50")
                else:
                    # Fallback if probability is not available
                    pred_value = prediction[0]
                    pred_name = CROP_MAPPING.get(pred_value, f"Unknown Crop ({pred_value})")
                    st.markdown(f"""
                        <div class="metric-card">
                            <h2 style="color: #2e7d32;">Recommended Crop</h2>
                            <h1 style="margin: 0;">{pred_name}</h1>
                        </div>
                    """, unsafe_allow_html=True)
        else:
            st.error("Model could not be loaded. Please check the model file.")
