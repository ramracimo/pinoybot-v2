import pickle
from itertools import product

from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report

from model import DATA_PATH, load_sentences, split_sentences, flatten_labels
from features import make_vectorizers, build_matrix

MODEL_PATH = "trained_model.pkl"

# Hyperparameter grids. Edit these to try other values.
NB_ALPHAS = [0.01, 0.05, 0.1, 0.3, 0.5, 1.0, 2.0]
TREE_DEPTHS = [10, 20, 30, 50, None]
TREE_LEAVES = [1, 2, 5, 10]


def candidate_models():
    """Yields (description, unfitted model) for every setting in the grids."""
    for alpha in NB_ALPHAS:
        yield f"NaiveBayes alpha={alpha}", MultinomialNB(alpha=alpha)

    for depth, leaf in product(TREE_DEPTHS, TREE_LEAVES):
        yield (
            f"DecisionTree max_depth={depth} min_samples_leaf={leaf}",
            DecisionTreeClassifier(
                max_depth=depth, min_samples_leaf=leaf, random_state=42
            ),
        )


def main():
    sentences = load_sentences(DATA_PATH)
    train, val, test = split_sentences(sentences)

    # Fit the vectorizers on TRAIN ONLY, then reuse them for val/test.
    char_vec, dict_vec = make_vectorizers()
    X_train = build_matrix([tokens for tokens, _ in train], char_vec, dict_vec, fit=True)
    X_val = build_matrix([tokens for tokens, _ in val], char_vec, dict_vec)
    X_test = build_matrix([tokens for tokens, _ in test], char_vec, dict_vec)

    y_train = flatten_labels(train)
    y_val = flatten_labels(val)
    y_test = flatten_labels(test)

    print("Feature matrix (train):", X_train.shape)
    print(f"\n{'macro F1':>9} {'accuracy':>9}  settings")

    best_desc, best_model, best_f1 = None, None, -1.0

    for desc, clf in candidate_models():
        clf.fit(X_train, y_train)
        pred = clf.predict(X_val)

        acc = accuracy_score(y_val, pred)
        macro_f1 = f1_score(y_val, pred, average="macro", zero_division=0)
        print(f"{macro_f1:9.4f} {acc:9.4f}  {desc}")

        # Keep only the best model so far to save memory.
        if macro_f1 > best_f1:
            best_desc, best_model, best_f1 = desc, clf, macro_f1

    print(f"\n##### Best on validation: {best_desc} (macro F1 {best_f1:.4f}) #####")
    print(classification_report(y_val, best_model.predict(X_val), zero_division=0))

    # Touch the test set once, only for the model chosen on validation.
    test_pred = best_model.predict(X_test)
    print("Test accuracy:", accuracy_score(y_test, test_pred))
    print(classification_report(y_test, test_pred, zero_division=0))

    # Save the model AND the fitted vectorizers.
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"model": best_model, "char_vec": char_vec, "dict_vec": dict_vec}, f)
    print("Saved to", MODEL_PATH)


if __name__ == "__main__":
    main()