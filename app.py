import os
import joblib
import streamlit as st

st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="wide"
)

# Load saved model and TF-IDF vectorizer
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

model = joblib.load(
    os.path.join(MODEL_DIR, "isot_logistic_regression.joblib")
)

tfidf = joblib.load(
    os.path.join(MODEL_DIR, "isot_tfidf_vectorizer.joblib")
)

st.title("📰 Fake News Detection")
st.write(
    "A machine learning demo using TF-IDF and Logistic Regression "
    "for fake news text classification."
)

st.info(
    "This model detects patterns learned from the ISOT dataset. "
    "It does not independently verify facts or determine whether a news "
    "story is true. Treat predictions as experimental."
)

article_text = st.text_area(
    "Paste a news article below:",
    height=250,
    placeholder="Paste the article text here..."
)

if st.button("Analyze Article", type="primary"):
    if not article_text.strip():
        st.warning("Please enter some article text first.")
    else:
        article_features = tfidf.transform([article_text])
        prediction = model.predict(article_features)[0]

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(article_features)[0]
            predicted_probability = probabilities[list(model.classes_).index(prediction)]

        if prediction == 0:
            st.error("Model prediction: Fake News")
        else:
            st.success("Model prediction: Real News")

        st.caption(
            f"Model confidence for this predicted class: "
            f"{predicted_probability:.1%}"
        )
        st.caption(
            "This confidence is not the probability that the article is factually true."
        )
