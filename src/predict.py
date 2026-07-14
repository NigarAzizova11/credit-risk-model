"""Score new applications with the trained model.

Usage:
    python src/predict.py path/to/applications.csv

The input csv can use either the original UCI column names or the short
ones from data_prep. Prints default probability and decision per row.
"""

import json
import sys

import joblib
import pandas as pd

from data_prep import prepare

DEFAULT_THRESHOLD = 0.5


def main(path):
    pipe = joblib.load("models/model.joblib")

    threshold = DEFAULT_THRESHOLD
    try:
        with open("reports/metrics.json") as f:
            threshold = json.load(f)["threshold"]
    except FileNotFoundError:
        pass

    df = prepare(pd.read_csv(path))
    df = df.drop(columns="target", errors="ignore")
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
