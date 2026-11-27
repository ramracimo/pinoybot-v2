"""
pinoybot.py

PinoyBot: Filipino Code-Switched Language Identifier

Tags each word in a code-switched Filipino-English text as "ENG", "FIL", or "OTH".
The model and vectorizers are trained in train.py and loaded here for prediction.
"""

import os
import pickle
from typing import List

from features import build_matrix

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trained_model.pkl")

# Loaded once on the first call, then reused.
_bundle = None


def _load_bundle():
    global _bundle
    if _bundle is None:
        with open(MODEL_PATH, "rb") as f:
            _bundle = pickle.load(f)
    return _bundle


# Main tagging function
def tag_language(tokens: List[str]) -> List[str]:
    """
    Tags each token in the input list with its predicted language.
    Args:
        tokens: List of word tokens (strings).
    Returns:
        tags: List of predicted tags ("ENG", "FIL", or "OTH"), one per token.
    """
    if len(tokens) == 0:
        return []

    bundle = _load_bundle()

    # build_matrix expects a list of sentences, so wrap the tokens in a list.
    X = build_matrix([tokens], bundle["char_vec"], bundle["dict_vec"], fit=False)
    predicted = bundle["model"].predict(X)

    return [str(tag) for tag in predicted]


if __name__ == "__main__":
    # Imported here so that importing pinoybot doesn't need pandas.
    from sklearn.metrics import accuracy_score, classification_report
    from model import DATA_PATH, load_sentences, split_sentences, flatten_labels

    # Same split as train.py (fixed random_state), so this is the held-out test set.
    sentences = load_sentences(DATA_PATH)
    train, val, test = split_sentences(sentences)

    eval_set = val

    # Run the real tag_language() on each sentence.
    y_true = flatten_labels(eval_set)
    y_pred = []
    for tokens, _ in eval_set:
        y_pred.extend(tag_language(tokens))

    print("\nSentences evaluated:", len(eval_set))
    print("Tokens evaluated:", len(y_true))
    print("Accuracy:", accuracy_score(y_true, y_pred))
    print(classification_report(y_true, y_pred, zero_division=0))

    # Show a few sentences with their actual vs. predicted tags.
    for tokens, labels in eval_set[:3]:
        print("\nTokens:   ", tokens)
        print("Actual:     ", labels)
        print("Predicted:", tag_language(tokens))