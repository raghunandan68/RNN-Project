import streamlit as st
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

MAX_LEN = 200
VOCAB_SIZE = 10000

st.set_page_config(
    page_title="IMDb Sentiment Analysis",
    page_icon="🎬",
    layout="wide"
)

@st.cache_resource
def load_rnn_model():
    return load_model("sentiment_rnn.h5")

@st.cache_resource
def load_word_index():
    with open("word_index.pkl", "rb") as f:
        return pickle.load(f)

model = load_rnn_model()
word_index = load_word_index()

def encode_review(review):
    review = review.lower()
    words = review.split()

    encoded = []

    for word in words:
        idx = word_index.get(word)

        if idx is not None:
            idx += 3

            if idx < VOCAB_SIZE:
                encoded.append(idx)
            else:
                encoded.append(2)
        else:
            encoded.append(2)

    return pad_sequences([encoded], maxlen=MAX_LEN)

st.title("🎬 IMDb Sentiment Analysis Using RNN")

tab1, tab2 = st.tabs(["Predict Sentiment", "Model Information"])

with tab1:

    review = st.text_area(
        "Enter Movie Review",
        height=200,
        placeholder="Example: This movie was amazing. The acting and story were fantastic..."
    )

    if st.button("Predict Sentiment"):

        if not review.strip():
            st.warning("Please enter a review.")
        else:

            sequence = encode_review(review)

            prediction = model.predict(sequence, verbose=0)[0][0]

            sentiment = (
                "😊 Positive Review"
                if prediction > 0.5
                else "😞 Negative Review"
            )

            confidence = (
                prediction * 100
                if prediction > 0.5
                else (1 - prediction) * 100
            )

            st.subheader("Prediction Result")

            if prediction > 0.5:
                st.success(sentiment)
            else:
                st.error(sentiment)

            st.metric(
                label="Confidence",
                value=f"{confidence:.2f}%"
            )

            st.write(f"Raw Score: {prediction:.4f}")

with tab2:

    st.subheader("Model Architecture")

    st.markdown("""
    - Embedding Layer (10000, 32)
    - SimpleRNN (32 Units)
    - Dense Layer (1 Unit, Sigmoid)
    """)

    st.subheader("Input")

    st.write(
        "Movie review text entered by the user."
    )

    st.subheader("Output")

    st.write(
        "Binary Sentiment Classification:"
    )

    st.write("✅ Positive")
    st.write("❌ Negative")