import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.preprocessing import LabelEncoder
import pandas as pd
import altair as alt

# === CONFIG ===
IMG_SIZE = 32
CLASSES = ['Blight', 'Common_Rust', 'Gray_Leave_Spot', 'Healthy']

EXPLANATIONS = {
    "Blight": "🟠 Blight causes yellowing and browning of leaves, often rapidly killing the plant.",
    "Common_Rust": "🟤 Common Rust appears as reddish-brown pustules on the leaves, reducing photosynthesis.",
    "Gray_Leave_Spot": "⚫ Gray Leaf Spot results in rectangular lesions, weakening plant health and yield.",
    "Healthy": "🟢 The leaf is healthy with no visible symptoms of disease."
}

# === Load model and label encoder ===
@st.cache_resource
def load_lenet_model():
    model = load_model('model/maize_disease_lenet.h5')
    encoder = LabelEncoder()
    encoder.fit(CLASSES)
    return model, encoder

model, label_encoder = load_lenet_model()

# === Title ===
st.set_page_config(layout="centered")
st.title("🌽 Maize Leaf Disease Predictor")
st.markdown("Upload a maize leaf image to predict its disease class using a LeNet-based CNN model.")

# === Upload image ===
uploaded_file = st.file_uploader("📂 Choose a maize leaf image...", type=["jpg", "jpeg", "png"])

if uploaded_file:
    # Load and show uploaded image (centered)
    image = Image.open(uploaded_file).convert('RGB')

    img_col1, img_col2, img_col3 = st.columns([1, 2, 1])
    with img_col2:
        st.image(image, caption="Uploaded Leaf", width=250)

    # Predict button
    if st.button("🔍 Predict"):
        # Resize image for model
        resized_image = image.resize((IMG_SIZE, IMG_SIZE))
        img_array = np.array(resized_image) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Predict
        prediction = model.predict(img_array)[0]
        top4_indices = prediction.argsort()[-4:][::-1]
        top4_labels = label_encoder.inverse_transform(top4_indices)
        top4_probs = prediction[top4_indices] * 100

        predicted_label = top4_labels[0]
        confidence = top4_probs[0]

        # Layout with columns
        left_col, right_col = st.columns(2)

        with left_col:
            st.success(f"✅ Predicted Class: **{predicted_label}**")
            st.markdown(f"📊 Confidence: **{confidence:.2f}%**")
            st.write("### 🔢 Top-4 Predictions:")
            for i in range(4):
                st.markdown(f"**{i+1}. {top4_labels[i]}** — {top4_probs[i]:.2f}%")

            

        with right_col:
            st.write("### 📊 Prediction Probabilities:")
            df = pd.DataFrame({
                'Class': top4_labels,
                'Probability (%)': top4_probs
            })

            chart = alt.Chart(df).mark_bar().encode(
                x=alt.X('Probability (%):Q', scale=alt.Scale(domain=[0, 100])),
                y=alt.Y('Class:N', sort='-x'),
                color=alt.Color('Class:N', legend=None)
            ).properties(width=400, height=300)

            st.altair_chart(chart, use_container_width=True)

        st.markdown("### 🧠 Explanation:")
        st.info(EXPLANATIONS.get(predicted_label, "No explanation available."))