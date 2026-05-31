import pickle
from keras.datasets import imdb
import streamlit as st
from tensorflow.keras.models import load_model
from keras.preprocessing.sequence import pad_sequences

word_index = imdb.get_word_index()

with open("word_index.pkl", "wb") as f:
    pickle.dump(word_index, f)

MAX_LEN = 200

@st.cache_resource
def load_rnn_model():
    return load_model("sentiment_rnn.h5")

model = load_rnn_model()

with open("word_index.pkl", "rb") as f:
    word_index = pickle.load(f)

st.set_page_config(page_title="IMDb Sentiment Analysis", layout="wide")

st.title("IMDB Sentiment Analysis Using RNN")

tab1, tab2 = st.tabs(["Predict Sentiment", "Model Information"])

def encode_review(review):
    review = review.lower()
    words = review.split()
    encoded = []
    for word in words:
        index = word_index.get(word)
        if index is not None:
            index += 3
            encoded.append(index if index < 10000 else 2)
        else:
            encoded.append(2)
    return pad_sequences([encoded], maxlen=MAX_LEN)

with tab1:
    review = st.text_area("Enter Movie Review")

    if st.button("Predict"):
        if review.strip() == "":
            st.warning("Please enter a review")
        else:
            sequence = encode_review(review)
            prediction = model.predict(sequence)[0][0]
            sentiment = "😊 Positive" if prediction > 0.5 else "😞 Negative"
            st.subheader("Prediction")
            st.success(sentiment)
            st.write(f"Score : {prediction:.4f}")

with tab2:
    st.subheader("RNN Architecture")

    st.markdown("""
    - Embedding(10000,32)
    - SimpleRNN(32)
    - Dense(1,Sigmoid)
    """)

    st.subheader("Input")
    st.write("Movie Review Text")

    st.subheader("Output")
    st.write("Positive or Negative Sentiment")