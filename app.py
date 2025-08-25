import streamlit as st
import tensorflow as tf
import cv2
from tensorflow.keras.models import load_model
import numpy as np
import tempfile



st.title("😊😢 Happy vs Sad Face Analysis")


model = load_model('happy_sad_model.h5')

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp"])

if uploaded_file is not None:
    # Display image
    st.image(uploaded_file, caption="Uploaded Image")

    # Save temporarily to read via OpenCV
    with tempfile.NamedTemporaryFile(delete=False) as temp_file:
        temp_file.write(uploaded_file.read())
        temp_path = temp_file.name

    # Read image using OpenCV
    img = cv2.imread(temp_path)

    # Resize and preprocess
    resize = tf.image.resize(img, (256, 256))
    input_tensor = np.expand_dims(resize / 255.0, axis=0)

    # Predict
    yhat = model.predict(input_tensor)[0][0]  # Correctly extract the scalar

    st.write(f"🧠 Prediction Score: {yhat:.4f}")

    # Show result
    if yhat > 0.5:
        st.error("😢 Predicted Image is **Sad**")
    else:
        st.success("😊 Predicted Image is **Happy**")