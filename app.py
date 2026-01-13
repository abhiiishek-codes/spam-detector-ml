import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np

@st.cache_resource
def load_model():
    df = pd.read_csv("sms.tsv", sep="\t", header=None, names=["label","message"])

    X = df["message"]
    y = df["label"]

    vectorizer = TfidfVectorizer()
    X_vectorized = vectorizer.fit_transform(X)

    X_train,X_test,y_train,y_test = train_test_split(X_vectorized,y,test_size=0.2,random_state=42)

    model = MultinomialNB()
    model.fit(X_train,y_train)

    accuracy = accuracy_score(y_test,model.predict(X_test))

    return model, vectorizer, accuracy

model, vectorizer, accuracy = load_model()

st.set_page_config(page_title="Spam Detector", page_icon="📩",layout="centered")

st.markdown("<h1 style='text-align:center;'>📩 Spam Message Detector</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>Detect whether a message is <b>Spam</b> or <b>Not Spam</b> using Machine Learning</p>",unsafe_allow_html=True)
st.markdown("---")

user_message = st.text_area(
    "✍️ Enter your message below:",
    height=120,
    placeholder="Example: Congratulations! You have won a free prize"
)

if st.button("🔍 Check Message"):
    if user_message.strip() == "":
        st.warning("⚠️ Please enter a message.")
    else:
        vectorized_msg = vectorizer.transform([user_message])
        prediction = model.predict(vectorized_msg)[0]
        probability = model.predict_proba(vectorized_msg).max()

        if prediction == "spam":
            st.error(f"🚨**SPAM MESSAGE**\n\nConfidence: **{probability*100:.2f}%**")
        else:
            st.success(f"✅**NOT SPAM (HAM)**\n\nConfidence: **{probability*100:.2f}%**")

st.markdown("---")

st.markdown(
    f"<p style='text-align:center;'>📊 Model Accuracy: <b>{accuracy*100:.2f}%</b></p>",
    unsafe_allow_html=True
)