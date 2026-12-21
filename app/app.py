
import streamlit as st
import numpy as np
import re
import pickle
from pathlib import Path
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

# Load saved files
@st.cache_resource
def load_artifacts():
    model = load_model(MODEL_DIR / "lstm_model.keras")

    with open(MODEL_DIR / "tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)

    with open(MODEL_DIR / "label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)

    return model, tokenizer, label_encoder

model, tokenizer, label_encoder = load_artifacts()

# Text cleaning
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# App interface
st.title("Customer Review Sentiment Analysis")
st.write("Analyze customer reviews using Deep Learning (LSTM).")

review = st.text_area("Enter your customer review:")

if st.button("Analyze Sentiment"):
    if review.strip():
        cleaned_review = clean_text(review)

        sequence = tokenizer.texts_to_sequences([cleaned_review])

        padded = pad_sequences(
            sequence,
            maxlen=200,
            padding="post",
            truncating="post"
        )

        prediction = model.predict(padded, verbose=0)
        predicted_class = np.argmax(prediction, axis=1)

        sentiment = label_encoder.inverse_transform(predicted_class)[0]

        st.success(f"Predicted Sentiment: {sentiment}")
    else:
        st.warning("Please enter a review.")
