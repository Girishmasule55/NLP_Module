import re
import streamlit as st
import nltk
import joblib
import pandas as pd
from nltk.sentiment import SentimentIntensityAnalyzer
from nlp_utils import clean_text, heuristic_sentiment

st.set_page_config(page_title="Airline Tweet Sentiment Analyzer", page_icon="✈️", layout="centered")

@st.cache_resource
def prepare_nltk():
    resources = [
        ("corpora/stopwords", "stopwords"),
        ("tokenizers/punkt", "punkt"),
        ("sentiment/vader_lexicon.zip/vader_lexicon/vader_lexicon.txt", "vader_lexicon"),
        ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
    ]
    for path, package in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.download(package, quiet=True)
            except Exception:
                pass
    # Newer NLTK releases use these resource names.
    for package in ("punkt_tab", "averaged_perceptron_tagger_eng"):
        try:
            nltk.download(package, quiet=True)
        except Exception:
            pass

@st.cache_resource
def load_model():
    return joblib.load("sentiment_model.joblib")

prepare_nltk()

st.title("✈️ Airline Tweet Sentiment Analyzer")
st.caption("Compare a simple rule-based baseline, VADER and a machine-learning model.")
with st.sidebar:
    st.header("About this project")
    st.write("Three-class sentiment classification of US airline tweets: negative, neutral and positive.")
    st.write("Dataset: [Twitter US Airline Sentiment on Kaggle](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment)")
    st.info("The machine-learning model is trained in NLP_PR1.ipynb. Run the notebook first to create sentiment_model.joblib.")

examples = {
    "Positive example": "Thank you @United, the crew was friendly and the flight was great!",
    "Negative example": "My flight is delayed again and customer service was very rude.",
    "Neutral example": "What time does flight 245 depart from Chicago?"
}
selected_example = st.selectbox("Try an example", ["Choose an example"] + list(examples))
default_text = examples.get(selected_example, "")
tweet = st.text_area("Paste an airline tweet", value=default_text, height=130, max_chars=5000)
approach = st.radio("Choose sentiment approach", ["Heuristic", "VADER", "ML model"], horizontal=True)

if st.button("Predict sentiment", type="primary", use_container_width=True):
    if not tweet.strip():
        st.warning("Please enter a tweet before predicting.")
    else:
        if len(tweet) > 500:
            tweet = tweet[:500]
            st.warning("Input was longer than 500 characters and has been truncated.")
        cleaned = clean_text(tweet)
        if not cleaned:
            st.warning("Nothing useful remained after cleaning. Try entering words rather than only a URL or symbols.")
        else:
            st.subheader("Cleaned text")
            st.write(cleaned)
            try:
                if approach == "Heuristic":
                    label, pos_score, neg_score = heuristic_sentiment(tweet)
                    st.caption(f"Lexicon scores — positive: {pos_score}, negative: {neg_score}")
                elif approach == "VADER":
                    analyzer = SentimentIntensityAnalyzer()
                    compound = analyzer.polarity_scores(tweet)["compound"]
                    label = "positive" if compound >= 0.05 else "negative" if compound <= -0.05 else "neutral"
                    st.caption(f"VADER compound score: {compound:.3f}")
                else:
                    model = load_model()
                    label = model.predict([cleaned])[0]
                    if hasattr(model, "predict_proba"):
                        probabilities = model.predict_proba([cleaned])[0]
                        st.subheader("Class probabilities")
                        st.bar_chart(pd.DataFrame({"Probability": probabilities}, index=model.classes_))
                if label == "positive":
                    st.success(f"Predicted sentiment: {label.upper()}")
                elif label == "negative":
                    st.error(f"Predicted sentiment: {label.upper()}")
                else:
                    st.warning(f"Predicted sentiment: {label.upper()}")
                with st.expander("Show POS tags"):
                    try:
                        tokens = nltk.word_tokenize(cleaned)
                        st.write(nltk.pos_tag(tokens))
                    except LookupError:
                        st.warning("NLTK POS-tagging data is unavailable. Restart the app after the download completes.")
            except FileNotFoundError:
                st.error("sentiment_model.joblib is missing. Run NLP_PR1.ipynb through the model-saving cell first.")
            except Exception as error:
                st.error(f"Prediction could not be completed: {error}")

st.divider()
st.caption("Educational project. Review predictions critically; sarcasm and context can be difficult for sentiment systems.")
