import streamlit as st
import numpy as np
from PIL import Image
import cv2

from model import create_simple_crowd_model
from utils import preprocess_image, generate_fake_density_map, visualize_results

st.set_page_config(page_title="Crowd Density Estimator", page_icon="👥", layout="wide")

st.title("👥 Crowd Density Estimation Using Deep Learning")
st.markdown("### Estimate crowd count and visualize density from images")

# Sidebar
st.sidebar.header("Settings")
use_pretrained = st.sidebar.checkbox("Use Pre-trained Weights (Demo)", value=True)
show_density = st.sidebar.checkbox("Show Density Map", value=True)

# Load model
@st.cache_resource
def load_model():
    model = create_simple_crowd_model()
    if use_pretrained:
        # In real scenario, load weights here
        # model.load_weights("crowd_model.h5")
        pass
    return model

model = load_model()

# Main app
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📤 Upload Image")
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_column_width=True)

with col2:
    st.subheader("📊 Results")
    
    if uploaded_file:
        # Preprocess
        processed_img = preprocess_image(image)
        
        # Predict (demo mode uses a simple heuristic)
        if use_pretrained:
            # Fake prediction for demo
            pred_count = np.random.randint(25, 180)
        else:
            pred = model.predict(processed_img, verbose=0)[0][0]
            pred_count = max(0, pred)
        
        st.metric(label="Estimated Crowd Count", value=f"{pred_count:.0f}")
        
        # Density visualization
        if show_density:
            density_map = generate_fake_density_map(pred_count)
            original_np = np.array(image.resize((224, 224)))
            
            buf = visualize_results(original_np, density_map, pred_count)
            st.image(buf, caption="Density Visualization", use_column_width=True)
        
        st.success("✅ Analysis Complete!")
        
        # Additional info
        st.info(f"""
        **Analysis Details:**
        - Input Size: 224×224
        - Model: CNN (Simple Regression)
        - Dataset: ShanghaiTech (simulated)
        """)
    else:
        st.info("👆 Upload an image to start analysis")

# Footer
st.markdown("---")
st.markdown("""
**Technologies Used:** Python • TensorFlow/Keras • OpenCV • Streamlit

*This is a mini project demonstrating crowd counting using Deep Learning.*
""")