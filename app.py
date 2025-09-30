import streamlit as st
import torch
from PIL import Image
import numpy as np
import os
from model.covidnet import COVIDNetModel
from utils.image_processor import process_covid_image, get_covid_labels

# Page configuration
st.set_page_config(
    page_title="COVID-Net AI Detector",
    page_icon="🦠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #ff4b4b;
        text-align: center;
        margin-bottom: 2rem;
    }
    .covid-positive { 
        background-color: #ffebee; 
        border-left: 5px solid #ff4b4b;
        padding: 1rem;
        border-radius: 5px;
    }
    .covid-negative { 
        background-color: #e8f5e8; 
        border-left: 5px solid #00cc96;
        padding: 1rem;
        border-radius: 5px;
    }
    .normal-finding { 
        background-color: #e3f2fd; 
        border-left: 5px solid #1f77b4;
        padding: 1rem;
        border-radius: 5px;
    }
    .risk-high { color: #ff4b4b; font-weight: bold; font-size: 1.2rem; }
    .risk-low { color: #00cc96; font-weight: bold; font-size: 1.2rem; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_covidnet_model():
    """Load and cache the COVID-Net model"""
    try:
        model = COVIDNetModel()
        model.load_model()
        return model
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        return None

def main():
    # Header
    st.markdown('<h1 class="main-header">🦠 COVID-Net Chest X-Ray Detector</h1>', unsafe_allow_html=True)
    
    st.markdown("""
    Welcome to COVID-Net AI Assistant! Upload a chest X-ray image to detect COVID-19, pneumonia, or normal findings.
    This tool uses COVID-Net model specifically designed for COVID-19 detection.
    """)
    
    # Sidebar
    st.sidebar.title("About COVID-Net")
    st.sidebar.info("""
    **COVID-Net** is a deep learning model that:
    - Analyzes chest X-ray images for COVID-19 signs
    - Differentiates between COVID-19, viral pneumonia, and normal cases
    - Provides confidence scores for each classification
    
    **Supported Classes:**
    - 🦠 COVID-19
    - 🫁 Viral Pneumonia  
    - ✅ Normal
    - 🦠 Bacterial Pneumonia
    """)
    
    st.sidebar.warning("""
    ⚠️ **Medical Disclaimer**
    This tool is for educational and research purposes only. 
    Never use for actual medical diagnosis.
    Always consult healthcare professionals.
    """)
    
    # Load model
    with st.spinner("🔄 Loading COVID-Net model... This may take a few seconds."):
        model = load_covidnet_model()
    
    if model is None:
        st.error("Failed to load the COVID-Net model. Please check the setup.")
        return
    
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📤 Upload Chest X-Ray")
        uploaded_file = st.file_uploader(
            "Choose a chest X-ray image", 
            type=['jpg', 'jpeg', 'png'],
            help="Upload a frontal chest X-ray image for analysis"
        )
        
        if uploaded_file is not None:
            # Display uploaded image
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded X-Ray Image", use_column_width=True)
            
            # Analysis button
            if st.button("🔍 Analyze Image", type="primary", use_container_width=True):
                with st.spinner("🦠 Analyzing for COVID-19 patterns..."):
                    try:
                        # Process image
                        processed_image = process_covid_image(image)
                        
                        # Make prediction
                        predictions = model.predict(processed_image)
                        
                        # Display results
                        display_covid_results(predictions)
                        
                    except Exception as e:
                        st.error(f"Analysis error: {e}")
    
    with col2:
        st.subheader("📊 Analysis Results")
        if uploaded_file is None:
            st.info("👆 Upload a chest X-ray image to get analysis results")
            st.image("assets/example_covid.jpg", caption="Example COVID-19 X-ray", use_column_width=True)
        else:
            if 'predictions' in st.session_state:
                display_covid_results(st.session_state.predictions)

def display_covid_results(predictions):
    """Display COVID-Net prediction results"""
    labels = get_covid_labels()
    
    # Get top prediction
    max_idx = np.argmax(predictions)
    max_prob = predictions[max_idx]
    diagnosis = labels[max_idx]
    
    st.subheader("🩺 Diagnosis Result")
    
    # Display based on diagnosis
    if diagnosis == "COVID-19":
        st.markdown(f'<div class="covid-positive">', unsafe_allow_html=True)
        st.error(f"🦠 **COVID-19 DETECTED**")
        st.write(f"**Confidence:** {max_prob*100:.2f}%")
        st.warning("High probability of COVID-19 infection detected")
        st.markdown('</div>', unsafe_allow_html=True)
        
    elif diagnosis == "Normal":
        st.markdown(f'<div class="covid-negative">', unsafe_allow_html=True)
        st.success(f"✅ **NORMAL FINDING**")
        st.write(f"**Confidence:** {max_prob*100:.2f}%")
        st.info("No signs of COVID-19 or pneumonia detected")
        st.markdown('</div>', unsafe_allow_html=True)
        
    else:
        st.markdown(f'<div class="normal-finding">', unsafe_allow_html=True)
        st.warning(f"🫁 **{diagnosis.upper()}**")
        st.write(f"**Confidence:** {max_prob*100:.2f}%")
        st.info("Signs of respiratory infection detected")
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Detailed probabilities
    st.subheader("📈 Detailed Probabilities")
    
    for i, (label, prob) in enumerate(zip(labels, predictions)):
        progress_color = "red" if label == "COVID-19" and prob > 0.5 else "orange" if prob > 0.3 else "green"
        
        col1, col2, col3 = st.columns([2, 1, 3])
        with col1:
            st.write(f"**{label}**")
        with col2:
            st.write(f"{prob*100:.1f}%")
        with col3:
            st.progress(float(prob), text="")
    
    # Medical advice
    st.subheader("💡 Recommended Actions")
    if diagnosis == "COVID-19":
        st.error("""
        - 🏥 Consult healthcare professional immediately
        - 🧪 Get PCR test confirmation
        - 🏠 Self-isolate and monitor symptoms
        - 🤒 Watch for breathing difficulties
        """)
    elif "Pneumonia" in diagnosis:
        st.warning("""
        - 🏥 Schedule doctor appointment
        - 💊 Follow prescribed treatment
        - 🛌 Get adequate rest
        - 💧 Stay hydrated
        """)
    else:
        st.success("""
        - ✅ No immediate action needed
        - 🩺 Continue regular health checkups
        - 🏃 Maintain healthy lifestyle
        - 😷 Practice preventive measures
        """)

if __name__ == "__main__":
    main()
