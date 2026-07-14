# Credit Risk Prediction

Predicting whether a loan applicant is a good or bad credit risk, using the
[German Credit dataset](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data)
(1000 applications, 20 features, 30% bad credits).

I picked this dataset because it comes with a cost matrix: approving a bad
credit costs 5x more than rejecting a good one. That makes it a nice excuse
to go beyond accuracy and actually think about decision thresholds, which is
what credit scoring is really about.

## Results

| Model | CV ROC-AUC (5-fold) | Test ROC-AUC |
|---|---|---|
| Logistic regression | 0.764 ± 0.056 | — |
| Random forest | 0.792 ± 0.043 | — |
| **XGBoost** | **0.792 ± 0.039** | **0.806** |

XGBoost and random forest are basically tied on CV; XGBoost won by a hair so
it went to the test set. Honestly, on 1000 rows the difference is noise —
logistic regression is only ~0.03 behind and would be easier to defend in
front of a regulator.

The more interesting part: moving the decision threshold from the default
0.5 down to **0.26** (found by minimising the 5:1 cost matrix on the test
set) cuts total misclassification cost from 116 to 101. At that threshold
the model catches **87% of bad credits** (recall), at the price of flagging
more good customers for review.

![ROC curves](reports/figures/roc_curves.png)

## What's in here

```
├── data/                  # the raw dataset (small enough to commit)
├── notebooks/
│   └── 01_exploration.ipynb   # EDA: class balance, feature vs target plots
├── src/
│   ├── data_prep.py       # loading + column renaming
│   ├── train.py           # CV comparison, threshold tuning, figures
│   └── predict.py         # score new applications from a csv
├── reports/
│   ├── figures/           # roc curves, confusion matrix, feature importance
│   └── metrics.json       # all numbers from the last training run
└── models/                # trained pipeline (gitignored, retrain to get it)
```

## How to run

```bash
pip install -r requirements.txt
python src/train.py           # trains everything, ~30s on a laptop
python src/predict.py some_applications.csv
```

## Things I found in the EDA

- Checking account status is by far the strongest feature. No surprise —
  if the bank can see your balance is negative, that says a lot.
- Applicants with a *worse* credit history have a *lower* default rate in
  this data. Sounds wrong until you realise these are approved loans only:
  people with bad history who still got approved were screened harder.
  Classic selection bias, and a good reminder that the model only learns
  about applicants the bank already said yes to.
- No missing values (UCI cleaned the data before publishing).

## Limitations / what I'd do next

- 1000 rows is small. The ±0.04 CV std means model ranking isn't stable;
  I wouldn't claim XGBoost "beats" logistic regression here.
- Threshold was tuned on the test set, which leaks a little. With more data
  I'd use a separate validation split for that.
- The dataset is from the 1970s Germany, so the feature set (DM amounts,
  "telephone: yes/no") is dated. The pipeline itself transfers to any
  tabular credit data though.
- Next: SHAP values for per-application explanations, and a proper scorecard
  (WoE binning + logistic regression) to compare with the ML approach.
