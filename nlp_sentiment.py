"""
Text sentiment classification: an NLP pipeline from preprocessing to evaluation.

Pipeline:
  1. Text preprocessing  -- lowercase, regex punctuation removal, tokenization,
     stop-word filtering.
  2. Feature engineering  -- Bag-of-Words via scikit-learn's CountVectorizer.
  3. Model               -- multinomial Logistic Regression baseline.
  4. Evaluation          -- accuracy + confusion matrix.

To stay self-contained this script generates a small synthetic positive/negative
review dataset, so it runs with no downloads. The exact same pipeline applies to
any labeled text corpus (e.g. financial-news headlines) -- swap in your own
(texts, labels) and the rest is unchanged.

Run:
    python nlp_sentiment.py
"""

import re
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "and",
    "in", "on", "for", "it", "this", "that", "i", "we", "they", "with",
}
PUNCT_RE = re.compile(r"[^\w\s]")


def preprocess(sentence):
    """Lowercase, strip punctuation, tokenize, drop stop-words."""
    sentence = PUNCT_RE.sub(" ", sentence.lower())
    return [w for w in sentence.split() if w not in STOPWORDS]


def build_synthetic_dataset(n_per_class=150, seed=0):
    """Generate simple positive/negative sentences from word banks."""
    rng = np.random.default_rng(seed)
    pos_words = ["great", "excellent", "profit", "growth", "strong", "gain",
                 "beat", "surge", "record", "upgrade", "outperform", "rally"]
    neg_words = ["loss", "weak", "decline", "miss", "drop", "cut", "risk",
                 "downgrade", "fall", "warning", "slump", "concern"]
    fillers = ["the company reported", "analysts noted", "the market saw",
               "results showed", "the quarter brought", "investors expect"]

    texts, labels = [], []
    for words, label in [(pos_words, 1), (neg_words, 0)]:
        for _ in range(n_per_class):
            f = rng.choice(fillers)
            chosen = rng.choice(words, size=rng.integers(2, 5), replace=True)
            texts.append(f + " " + " ".join(chosen))
            labels.append(label)
    return texts, np.array(labels)


def train_model(train_texts, train_labels):
    joined = [" ".join(preprocess(t)) for t in train_texts]
    vectorizer = CountVectorizer()
    X = vectorizer.fit_transform(joined)
    model = LogisticRegression(max_iter=1000).fit(X, train_labels)
    return model, vectorizer


def evaluate(model, vectorizer, test_texts, test_labels):
    joined = [" ".join(preprocess(t)) for t in test_texts]
    X = vectorizer.transform(joined)
    preds = model.predict(X)
    return preds, accuracy_score(test_labels, preds)


def main():
    texts, labels = build_synthetic_dataset()
    X_tr, X_te, y_tr, y_te = train_test_split(
        texts, labels, test_size=0.25, random_state=42, stratify=labels
    )

    model, vectorizer = train_model(X_tr, y_tr)
    preds, acc = evaluate(model, vectorizer, X_te, y_te)

    print(f"Vocabulary size: {len(vectorizer.vocabulary_)}")
    print(f"Test accuracy:   {acc:.3f}")
    print("Confusion matrix (rows = true [neg, pos], cols = predicted):")
    print(confusion_matrix(y_te, preds))


if __name__ == "__main__":
    main()
