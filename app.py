import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load trained model
model = load_model("model/digit_model.keras")

st.title("AI-Based Handwritten Digit Recognition")
st.write("Upload one or more digit images")

uploaded_files = st.file_uploader(
    "Upload digit images",
    type=["png", "jpg", "jpeg"],
    accept_multiple_files=True
)

if uploaded_files:

    for uploaded_file in uploaded_files:

        st.markdown("---")
        st.subheader(f"File: {uploaded_file.name}")

        file_bytes = np.asarray(
            bytearray(uploaded_file.read()),
            dtype=np.uint8
        )

        # Read image in grayscale
        img = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)

        st.image(
            img,
            caption="Uploaded Image",
            use_container_width=True
        )

        # Convert to MNIST style
        img = cv2.bitwise_not(img)

        # Threshold
        _, img = cv2.threshold(
            img,
            128,
            255,
            cv2.THRESH_BINARY
        )

        # Resize to 28x28
        img = cv2.resize(img, (28, 28))

        # Normalize
        img = img.astype("float32") / 255.0

        # Reshape for CNN
        img = img.reshape(1, 28, 28, 1)

        # Predict
        prediction = model.predict(img, verbose=0)

        digit = np.argmax(prediction)
        confidence = np.max(prediction) * 100

        st.success(f"Predicted Digit: {digit}")
        st.info(f"Confidence: {confidence:.2f}%")

        st.subheader("Probability Distribution")

        for i, prob in enumerate(prediction[0]):
            st.write(f"Digit {i}: {prob * 100:.2f}%")

        st.bar_chart(prediction[0])