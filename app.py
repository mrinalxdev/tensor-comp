import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))

from tensor_compressor import compress_image, compress_by_energy, calculate_error_map

st.set_page_config(page_title="Tensor SVD Compressor", layout="wide")

st.title("tensor image")
st.markdown("""
Compress images using **Singular Value Decomposition (SVD)**. 
Treat the image as a tensor $(H, W, C)$, decompose it, and reconstruct it.
""")


st.sidebar.header("Configuration")


uploaded_file = st.sidebar.file_uploader("Upload an Image", type=["jpg", "jpeg", "png"])

if uploaded_file:

    image = Image.open(uploaded_file)
    img_array = np.array(image)


    mode = st.sidebar.radio("Compression Mode", ["Manual (k)", "Smart (Energy)"])
    
    compressed_array = None
    actual_k = 0
    metric_label = ""
    metric_value = ""


    if mode == "Manual (k)":
        k_val = st.sidebar.slider("Singular Values (k)", min_value=1, max_value=500, value=50, step=1)
        max_k = min(img_array.shape[0], img_array.shape[1])
        actual_k = min(k_val, max_k)
        
        if k_val > max_k:
            st.warning(f"k cannot exceed image dimensions ({max_k}). Using {max_k}.")
            
        compressed_array = compress_image(img_array, actual_k)
        metric_label = "k Selected"
        metric_value = str(actual_k)

    
    elif mode == "Smart (Energy)":
        energy_threshold = st.sidebar.slider("Retain Energy (%)", min_value=50.0, max_value=99.9, value=95.0, step=0.1) / 100.0
        
        with st.spinner("Calculating optimal k..."):
            compressed_array, actual_k = compress_by_energy(img_array, energy_threshold)
            
        metric_label = "Energy Retained"
        metric_value = f"{energy_threshold*100:.1f}%"
        
        st.sidebar.info(f"Auto-selected k: {actual_k}")
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Original Image")
        st.image(image)

    with col2:
        st.subheader("Compressed Image")
        st.image(compressed_array)
        st.metric("Compression Setting", metric_value, label_visibility="collapsed")
        st.caption(f"Using k={actual_k}")

    st.divider()
    st.subheader("Compression Analysis")
    
    error_map = calculate_error_map(img_array, compressed_array)
    cmap = plt.get_cmap('jet')
    colored_error_map = cmap(error_map / 255.0) 
    colored_error_map = (colored_error_map[:, :, :3] * 255).astype(np.uint8) 

    st.markdown("**Residual Error Map (Heatmap)**")
    st.caption("Brighter colors (Red/Yellow) indicate areas where the most data was lost.")
    st.image(colored_error_map)


    # st.divider()
    # st.subheader("Singular Value Spectrum")
    # fig, ax = plt.subplots()
    # channel = img_array[:, :, 0].astype(np.float64) / 255.0
    # _, s, _ = np.linalg.svd(channel, full_matrices=False)

    # x_vals = np.arange(len(s))
    
    # ax.plot(x_vals, s, color='purple', alpha=0.6)
    

    # ax.axvline(x=actual_k, color='red', linestyle='--', label=f'Current k ({actual_k})')
    
    # if mode == "Smart (Energy)":
    #     # FIX: Compare numpy array x_vals instead of range()
    #     ax.fill_between(x_vals, s, where=(x_vals < actual_k), color='green', alpha=0.1, label='Retained Energy')
    
    # ax.set_title("Singular Values (Decay)")
    # ax.set_xlabel("Index")
    # ax.set_ylabel("Magnitude")
    # ax.legend()
    # ax.grid(True, alpha=0.3)
    # st.pyplot(fig)

else:
    st.info("upload the image to get started :)")