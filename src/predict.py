"""Score new applications with the trained model.

Usage:
    python src/predict.py path/to/applications.csv

The input csv needs the same columns as the training data (minus the target).
Prints default probability and the accept/review decision per row.
"""

import sys

import joblib
import pandas as pd

THRESHOLD = 0.5  # overwritten below if metrics.json exists


def main(path):
    pipe = joblib.load("models/model.joblib")

    threshold = THRESHOLD
    try:
        import json
        with open("reports/metrics.json") as f:
            threshold = json.load(f)["threshold"]
    except FileNotFoundError:
        pass

    df = pd.read_csv(path)
    proba = pipe.predict_proba(df)[:, 1]

    out = pd.DataFrame({
        "default_probability": proba.round(3),
        "decision": ["review" if p >= threshold else "accept" for p in proba],
    })
    print(out.to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python src/predict.py <csv>")
    main(sys.argv[1])
