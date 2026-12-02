import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="wide"
)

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
    "An empirical evaluation of Logistic Regression and Linear SVM "
    "for fake news detection and cross-dataset generalization."
)

st.info(
    "This model classifies text using patterns learned from the ISOT dataset. "
    "It does not independently verify facts. Predictions are experimental."
)

prediction_tab, results_tab = st.tabs(
    ["Fake News Prediction", "Research Results & Comparison"]
)

with prediction_tab:
    st.subheader("Analyze a news article")

    article_text = st.text_area(
        "Paste article body text:",
        height=250,
        placeholder="Paste the article text here..."
    )

    if st.button("Analyze Article", type="primary"):
        if not article_text.strip():
            st.warning("Please enter some article text first.")
        else:
            features = tfidf.transform([article_text])
            prediction = model.predict(features)[0]

            probabilities = model.predict_proba(features)[0]
            confidence = probabilities[
                list(model.classes_).index(prediction)
            ]

            if prediction == 0:
                st.error("Model prediction: Fake News")
            else:
                st.success("Model prediction: Real News")

            st.caption(
                f"Model confidence for this predicted class: {confidence:.1%}"
            )
            st.caption(
                "This confidence is not the probability that the article is true."
            )

with results_tab:
    st.subheader("Cross-Dataset Experiment Results")

    results = pd.DataFrame([
        ["ISOT → ISOT", "Logistic Regression", 98.83, 98.83],
        ["ISOT → ISOT", "Linear SVM", 99.50, 99.50],
        ["ISOT → BuzzFeed", "Logistic Regression", 20.18, 19.28],
        ["ISOT → BuzzFeed", "Linear SVM", 13.16, 13.05],
        ["BuzzFeed → BuzzFeed", "Logistic Regression", 92.54, 61.08],
        ["BuzzFeed → BuzzFeed", "Linear SVM", 95.18, 48.76],
        ["BuzzFeed → ISOT", "Logistic Regression", 48.28, 32.79],
        ["BuzzFeed → ISOT", "Linear SVM", 48.21, 32.64],
    ], columns=[
        "Train → Test",
        "Model",
        "Accuracy (%)",
        "Macro-F1 (%)"
    ])

    st.dataframe(results, use_container_width=True, hide_index=True)

    st.markdown("#### Macro-F1 comparison")
    chart_data = results.pivot(
        index="Train → Test",
        columns="Model",
        values="Macro-F1 (%)"
    )
    st.bar_chart(chart_data)

    st.markdown("#### Main observation")
    st.write(
        "Both models performed strongly on held-out ISOT data, "
        "but performance dropped sharply when tested on BuzzFeed. "
        "This indicates limited cross-dataset generalization."
    )

    st.warning(
        "BuzzFeed is highly imbalanced: its prepared dataset contains "
        "1,083 mostly-true and 57 mostly-false articles. The BuzzFeed "
        "test split contains only 11 mostly-false articles, so those "
        "results are exploratory and should be interpreted cautiously."
    )

    st.caption(
        "The labels reflect the source datasets' annotations. "
        "The models learn dataset patterns and should not be treated "
        "as independent fact-checking systems."
    )
