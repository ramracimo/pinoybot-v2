import os
import pandas as pd

from model import DATA_PATH, split_sentences
from features import token_features

OUT_PATH = "data/dataset_with_features.csv"

# Readable column headers for the original columns.
ID_HEADERS = {
    "sentence_id": "Sentence ID",
    "word_id": "Word ID",
    "word": "Word",
    "label": "Label",
    "split": "Split",
}

# Readable column headers for each feature produced by token_features().
# Edit the right-hand side to rename a column.
FLAG_HEADERS = {
    "is_punct": "Is Punctuation",
    "is_single_cap": "Is Single Capital Letter",
    "cap_not_first": "Capitalized Mid-Sentence",
    "all_caps": "All Caps",
    "length": "Length (scaled 0-1)",
    "BOS": "Start of Sentence",
    "EOS": "End of Sentence",
    "prev_is_cap": "Previous Is Capitalized",
    "prev_is_punct": "Previous Is Punctuation",
    "next_is_cap": "Next Is Capitalized",
    "next_is_punct": "Next Is Punctuation",
}

# token_features() stores these as one-hot style keys like "prev_word=kita".
# For a readable CSV they become a single text column instead.
TEXT_HEADERS = {
    "shape": "Word Shape",
    "word": "Lowercase Word",
    "prev_word": "Previous Word",
    "prev_suffix3": "Previous Word Suffix (3)",
    "next_word": "Next Word",
    "next_suffix3": "Next Word Suffix (3)",
}


def features_to_row(feats):
    row = {}
    for name, header in FLAG_HEADERS.items():
        row[header] = feats.get(name, 0)            # missing = 0
    for name, header in TEXT_HEADERS.items():
        row[header] = ""                              # missing = empty
    for key in feats:
        if "=" in key:
            name, value = key.split("=", 1)         # split on the FIRST "=" only
            if name in TEXT_HEADERS:
                row[TEXT_HEADERS[name]] = value
    return row


def main():
    df = pd.read_csv(DATA_PATH, dtype=str, keep_default_na=False)
    df["word_id"] = df["word_id"].astype(int)
    df["sentence_id"] = df["sentence_id"].astype(int)
    df = df.sort_values(["sentence_id", "word_id"])

    # Group into sentences, keeping the ids so we can write them back out.
    sentences = []
    for sid, group in df.groupby("sentence_id", sort=False):
        sentences.append((sid, group))

    # Same 70/15/15 split as train.py (same random_state), so the Split
    # column tells you which rows were train / val / test.
    train, val, test = split_sentences(sentences)
    split_of = {}
    for name, part in [("train", train), ("val", val), ("test", test)]:
        for sid, _ in part:
            split_of[sid] = name

    records = []
    for sid, group in sentences:
        tokens = group["word"].tolist()
        for i, (_, r) in enumerate(group.iterrows()):
            row = {
                ID_HEADERS["sentence_id"]: sid,
                ID_HEADERS["word_id"]: r["word_id"],
                ID_HEADERS["word"]: r["word"],
                ID_HEADERS["label"]: r["label"],
                ID_HEADERS["split"]: split_of[sid],
            }
            row.update(features_to_row(token_features(tokens, i)))
            records.append(row)

    out = pd.DataFrame(records)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    out.to_csv(OUT_PATH, index=False)
    print(f"Wrote {len(out)} rows x {out.shape[1]} columns to {OUT_PATH}")
    print(list(out.columns))


if __name__ == "__main__":
    main()
