import streamlit as st
from PIL import Image
import numpy as np
import io
from utils import generate_mask, inpaint_image

st.title("Virtual Try-On: AI Clothing Inpainting")

# 1. Image upload
uploaded_file = st.file_uploader("Upload your image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Original Image", use_column_width=True)

    # 2. Region selection
    region = st.radio("Select region to try on:", ("Upper Region", "Lower Region"))

    # 3. Prompt input
    prompt = st.text_input(f"Describe the clothing item for the {region.lower()} (e.g., 'A Hawaiian shirt'):")

    if st.button("Try On!") and prompt:
        with st.spinner("Generating mask and inpainting..."):
            mask = generate_mask(image, region)
            result = inpaint_image(image, mask, prompt)
        st.subheader("Try-On Result")
        st.image(result, caption="Virtual Try-On", use_column_width=True)
        st.subheader("Mask Used")
        st.image(mask, caption="Mask", use_column_width=True)
else:
    st.info("Please upload an image to begin.")
