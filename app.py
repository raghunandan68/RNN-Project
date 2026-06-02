import streamlit as st
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

MAX_LEN = 200

st.set_page_config(page_title="IMDb Sentiment Analysis", layout="wide")

@st.cache_resource
def load_model_file():
    return load_model("sentiment_rnn.h5")

@st.cache_resource
def load_vocab():
    with open("word_index.pkl", "rb") as f:
        return pickle.load(f)

model = load_model_file()
word_index = load_vocab()

def encode_review(review):
    review = review.lower().split()
    encoded = []
    for word in review:
        idx = word_index.get(word)
        if idx is not None:
            idx += 3
            encoded.append(idx if idx < 10000 else 2)
        else:
            encoded.append(2)
    return pad_sequences([encoded], maxlen=MAX_LEN)

st.title("IMDb Sentiment Analysis Using RNN")

tab1, tab2 = st.tabs(["Predict Sentiment", "Model Info"])

with tab1:
    review = st.text_area("Enter Movie Review")
    if st.button("Predict"):
        if review.strip():
            seq = encode_review(review)
            pred = model.predict(seq, verbose=0)[0][0]
            label = "😊 Positive" if pred > 0.5 else "😞 Negative"
            st.success(label)
            st.write("Score:", float(pred))
        else:
            st.warning("Enter text")

with tab2:
    st.subheader("RNN Architecture")
    st.markdown("- Embedding(10000,32)\n- SimpleRNN(32)\n- Dense(1,Sigmoid)")
    st.subheader("Input")
    st.write("Movie Review Text (tokenized and padded to length 200)")
    st.subheader("Output")
    st.write("Sentiment classification result")
    st.write("😊 Positive if score > 0.5")
    st.write("😞 Negative if score ≤ 0.5")
    st.subheader("About Model")
    st.write("Trained on IMDb dataset using SimpleRNN for binary sentiment classification")
