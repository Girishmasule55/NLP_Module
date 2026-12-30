"""Shared text-cleaning and heuristic sentiment utilities for the project."""
import re

POSITIVE_WORDS = {
    "amazing", "awesome", "best", "brilliant", "comfortable", "excellent",
    "fantastic", "friendly", "good", "great", "happy", "helpful", "love",
    "lovely", "nice", "on time", "perfect", "quick", "recommend", "smooth",
    "thanks", "thank", "wonderful", " prompt", "appreciate", "easy", "efficient",
    "pleasant", "polite", "super", "wonderful", "welcome", "win", "enjoy"
}
NEGATIVE_WORDS = {
    "awful", "bad", "cancelled", "canceled", "delay", "delayed", "disappointed",
    "disgusting", " terrible", "horrible", "late", "lost", "missing", "never",
    "poor", "problem", "refund", "rude", "stuck", "terrible", "unacceptable",
    "wait", "waiting", "worst", "wrong", "fail", "failed", "broken", "hate",
    "frustrated", "issue", "issues", "missed", "nightmare", "slow", "unhappy",
    "unhelpful", "worse", "complaint", "disappointing"
}
NEGATIONS = {"no", "not", "nor", "never", "cannot", "can't", "didn't", "don't", "isn't", "wasn't"}


def clean_text(text):
    """Lowercase text and remove common Twitter noise while keeping hashtag words."""
    if text is None:
        return ""
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#(\w+)", r"\1", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def heuristic_sentiment(text):
    """Small lexicon baseline with a simple two-token negation window."""
    words = clean_text(text).split()
    positive = 0
    negative = 0
    for index, word in enumerate(words):
        negated = any(previous in NEGATIONS for previous in words[max(0, index - 2):index])
        if word in POSITIVE_WORDS:
            if negated:
                negative += 1
            else:
                positive += 1
        elif word in NEGATIVE_WORDS:
            if negated:
                positive += 1
            else:
                negative += 1
    if positive > negative:
        label = "positive"
    elif negative > positive:
        label = "negative"
    else:
        label = "neutral"
    return label, positive, negative
