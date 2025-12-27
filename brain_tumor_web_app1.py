import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import os

# Page configuration
st.set_page_config(
    page_title="Brain Tumor MRI Classifier",
    layout="wide"
)

# Title
st.title("🧠 Brain Tumor MRI Classification System")
st.markdown("""
This AI tool helps classify brain MRI images into tumor types:
- **Glioma**
- **Meningioma**
- **No Tumor**
- **Pituitary Tumor**

**Note**: For educational/research purposes only. Consult medical professionals.
""")

# Sidebar
with st.sidebar:
    st.header("About")
    st.markdown("""
    **Features:**
    - Deep Learning classification
    - Transfer Learning with VGG16
    - Real-time predictions
    
    **Instructions:**
    1. Upload MRI image
    2. Click Analyze
    3. View results
    """)

# Load model
@st.cache_resource
def load_model():
    # Check for model files
    model_files = ['brain_tumor_final_model.h5', 'best_brain_tumor_model.h5']
    for model_file in model_files:
        if os.path.exists(model_file):
            try:
                model = keras.models.load_model(model_file)
                st.sidebar.success(f"Loaded: {model_file}")
                return model
            except:
                continue
    
    st.sidebar.error("No model file found!")
    st.sidebar.info("Run training first or download model.")
    return None

model = load_model()

# Class names
CLASS_NAMES = ["glioma", "meningioma", "no_tumor", "pituitary"]
CLASS_DISPLAY = {
    "glioma": "Glioma Tumor",
    "meningioma": "Meningioma Tumor",
    "no_tumor": "No Tumor",
    "pituitary": "Pituitary Tumor"
}

# Preprocess image
def preprocess_image(image):
    img = image.resize((224, 224))
    img_array = np.array(img) / 255.0
    
    if len(img_array.shape) == 2:  # Grayscale
        img_array = np.stack([img_array] * 3, axis=-1)
    elif img_array.shape[2] == 4:  # RGBA
        img_array = img_array[:, :, :3]
    
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# File upload
uploaded_file = st.file_uploader("Choose MRI image", type=['jpg', 'jpeg', 'png'])

# Layout
col1, col2 = st.columns(2)

with col1:
    st.subheader("Input Image")
    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image, use_column_width=True)
        st.info(f"Size: {image.size} | Format: {image.format}")

with col2:
    st.subheader("Results")
    
    if uploaded_file and model:
        if st.button("🔍 Analyze", type="primary"):
            with st.spinner("Processing..."):
                # Predict
                img_array = preprocess_image(image)
                predictions = model.predict(img_array, verbose=0)[0]
                
                # Get results
                top_idx = np.argmax(predictions)
                top_class = CLASS_NAMES[top_idx]
                top_conf = predictions[top_idx]
                
                # Display
                st.markdown("---")
                st.success(f"**Prediction:** {CLASS_DISPLAY[top_class]}")
                st.info(f"**Confidence:** {top_conf:.1%}")
                
                # Progress bar
                st.progress(float(top_conf))
                
                # All predictions
                st.markdown("**All probabilities:**")
                for i, (cls, prob) in enumerate(zip(CLASS_NAMES, predictions)):
                    st.write(f"- {CLASS_DISPLAY[cls]}: {prob:.1%}")
                
                # Warning
                st.markdown("---")
                st.warning("⚠️ For educational purposes only. Consult doctors.")
    
    elif uploaded_file and not model:
        st.error("Model not loaded! Train or download model first.")
    else:
        st.info("👈 Upload an MRI image to analyze")

# Footer
st.markdown("---")
st.caption("Brain Tumor Classification System | Deep Learning Project")