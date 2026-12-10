# Churn Prediction — DSAID

Predicting which users of a music streaming service (Sparkify-like) will **cancel their subscription**, from raw activity logs.

## Problem

- **Data**: event logs (one row per user action: song played, thumbs up/down, ad, downgrade page, etc.) from **Oct 1 to Nov 20, 2018**.
  - `train.parquet`: users whose cancellations are visible (`Cancellation Confirmation` page).
  - `test.parquet`: 2,904 users, **none has cancelled yet** in the logs.
- **Target**: will the user churn **within the 10 days after Nov 20**?
- **Metric**: **balanced accuracy** on 0/1 predictions.

The key difficulty: the model must predict the **future** from past behaviour, while train and test users differ strongly (adversarial AUC ≈ 0.998).

## Approach

### 1. Building training examples (cut-off dates)
To mimic the test situation, we "stop the clock" at several **cut-off dates** in the train period:
features are computed **only from logs before the cut-off**, and the label is whether the user churns
in the following 10 days. We also build "Model A" examples: each churner observed **just before** churning,
and non-churners at end dates drawn from the same distribution (avoids a history-length leak).

### 2. Feature engineering (~150 features per user)
- **Engagement**: songs, sessions, listening time, active days (per day, recent windows 1/3/7/14/28 days)
- **Dissatisfaction**: thumbs down, ads per song, errors, help, *Downgrade* page visits
- **Trends**: recent activity vs. usual activity, slopes, gaps between sessions
- **Recency**: days since last thumbs down / downgrade / ad...
- **Profile**: free/paid, tenure, device, region (local time zone)
- Empirical-Bayes smoothing and cohort z-scores

### 3. Stage 1 — several complementary "pillars"
| Pillar | Method |
|---|---|
| P1 | Poisson survival model (LightGBM / XGBoost / CatBoost) |
| P2 | Accelerated Failure Time survival model (XGBoost) |
| P3 | "Model A": full history just before churn (5 bags) |
| P4 | Direct 10-day classification + factorized model P(active) × P(churn \| active) |
| P5 | Deep learning on the last 100 actions (Conv1D + BiGRU) |
| P6 | NLP (TF-IDF on action sequences) |

All pillars use the **same 5 user-grouped folds** (no leakage between folds).

### 4. Stage 2 — blending
Pillar predictions are combined by a **calibrated convex combination** (non-negative weights, L2 regularisation),
and by a weighted **rank average**.

### 5. Threshold
Since the metric is balanced accuracy, the threshold matters a lot. We compare a threshold computed in validation
(relative Bayes threshold) with fixed shares of users predicted as churners.

## Results (Kaggle public leaderboard)

| Submission | Score |
|---|---|
| v13 — rank blend, validation threshold (`rank_q`) | **0.69984** |
| v13 — relative Bayes threshold (`bayes_rel`) | 0.69959 |
| v13 — convex blend, validation threshold (`convex_q`) | 0.69625 |

Out-of-fold validation (v13): AUC ≈ **0.777**, balanced accuracy ≈ **0.71**.

## Key findings
- **Threshold**: the best share of users predicted as churners is around **35–37 %**, not 50 %.
- **Weak pillar removed**: dropping the NLP pillar improved the blend.
- **Calendar leakage**: `tenure_days` combined with `reg_before_oct1` reveals the cut-off date,
  which makes the test set (Nov 20, a date never seen in training) almost perfectly recognisable.
- Simpler approaches (single LightGBM, LightGBM + XGBoost) reached 0.67–0.68; the multi-pillar blend reached ~0.70.

## How to run
1. Put `train.parquet`, `test.parquet` and `example_submission.csv` next to the notebook
   (data not included in this repository: available on the competition page).
2. Run the notebook (Google Colab recommended, ~2h30 on the full train set).
3. The pillar predictions are saved (`v13_oof_meta.parquet`, `v13_test_meta.parquet`), so blends and thresholds
   can be recomputed **in seconds** without retraining.

## Requirements
`python 3`, `pandas`, `numpy`, `pyarrow`, `scikit-learn`, `lightgbm`, `xgboost`, `catboost`, `scipy`, `torch`, `psutil`
