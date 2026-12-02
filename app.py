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

prediction_tab, results_tab, dataset_tab = st.tabs([
    "Fake News Prediction",
    "Research Results & Comparison",
    "Dataset Analysis"
])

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

    st.markdown("#### Confusion Matrix")

    confusion_matrices = {
        "ISOT → ISOT | Logistic Regression": [[4502, 68], [35, 4207]],
        "ISOT → ISOT | Linear SVM": [[4541, 29], [15, 4227]],
        "ISOT → BuzzFeed | Logistic Regression": [[11, 0], [182, 35]],
        "ISOT → BuzzFeed | Linear SVM": [[11, 0], [198, 19]],
        "BuzzFeed → BuzzFeed | Logistic Regression": [[3, 8], [9, 208]],
        "BuzzFeed → BuzzFeed | Linear SVM": [[0, 11], [0, 217]],
        "BuzzFeed → ISOT | Logistic Regression": [[12, 4558], [0, 4242]],
        "BuzzFeed → ISOT | Linear SVM": [[6, 4564], [0, 4242]],
    }

    selected_experiment = st.selectbox(
        "Select an experiment:",
        list(confusion_matrices.keys())
    )

    matrix = pd.DataFrame(
        confusion_matrices[selected_experiment],
        index=["Actual Fake", "Actual Real"],
        columns=["Predicted Fake", "Predicted Real"]
    )

    st.dataframe(matrix, use_container_width=True)

    st.caption(
        "Rows show the actual class; columns show the model's prediction."
    )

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

with dataset_tab:
    st.subheader("Dataset Overview")

    isot_col, buzz_col = st.columns(2)

    with isot_col:
        st.markdown("### ISOT")
        st.metric("Prepared articles", "44,058")
        st.write("Fake: 22,848")
        st.write("Real: 21,210")

        isot_distribution = pd.DataFrame({
            "Class": ["Fake", "Real"],
            "Articles": [22848, 21210]
        }).set_index("Class")

        st.bar_chart(isot_distribution)

    with buzz_col:
        st.markdown("### BuzzFeed")
        st.metric("Prepared articles", "1,140")
        st.write("Mostly false: 57")
        st.write("Mostly true: 1,083")

        buzz_distribution = pd.DataFrame({
            "Class": ["Mostly false", "Mostly true"],
            "Articles": [57, 1083]
        }).set_index("Class")

        st.bar_chart(buzz_distribution)

    st.markdown("### Data preparation notes")

    st.write(
        "- Exact duplicate rows were removed from ISOT."
    )
    st.write(
        "- Shared article text appearing under both ISOT classes was removed."
    )
    st.write(
        "- BuzzFeed's mixed and no-factual-content labels were excluded "
        "from the binary classification experiments."
    )
    st.write(
        "- Conflicting duplicate BuzzFeed article texts were removed."
    )

    st.warning(
        "The datasets use different labeling schemes and have different "
        "class distributions. BuzzFeed is especially imbalanced, so "
        "accuracy alone can be misleading."
    )
