# Freight rate prediction

Predict the price of a truck load from its distance, locations, truck type, weight and weekday.

## Run

Python 3.13 was used.

```bash
python -m venv .venv
.venv/Scripts/activate            # Mac or Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python train_and_compare.py       # train every model, compare them, show the winner
```

Results are saved as they finish, so a rerun continues where it stopped. Add `--fresh` to start again.

## How models are compared

Every method gets the same cleaned loads and the same inputs, and predicts the same thing (price per
mile, then multiplied by distance). So a difference in score comes from the method, not from the data.

| Step | Learns from | Guesses | Why |
|---|---|---|---|
| 1. Tune | Jan-Jun | Jul-Aug | Choose the best setting for each method |
| 2. Compare | Jan-Aug | Sep-Oct | Choose the best method, on months that did not choose the settings |
| Extra check | Days 1-20 of each month | The remaining days | Does it hold on a different date split? |
| Extra check | Loads without 8 hidden cities | Loads that touch those cities | Does it work for cities it has never seen? |

Tuning and comparing use different months because the best of several settings can win partly by luck.
Later months are always the ones guessed, because the real task is to predict Nov-Dec from Jan-Oct.

The score is RMSE in dollars: the typical miss, where big misses count more. Lower is better. It leaves
out the roughly 1.4% of loads whose price is more than 2x away from what similar loads cost.

## Why these methods

Each method tests a different idea about how prices work. They go from simple to complex, so we can see
whether extra complexity earns its place.

| Method | How it guesses | Question it answers |
|---|---|---|
| Linear regression | One formula: each input adds or removes some cost | Is a simple formula enough? This is the baseline |
| Nearest neighbors | Averages the most similar past loads | Is it enough to look up similar loads? |
| Decision tree | A chain of yes/no questions | Do simple if/then rules explain the price? |
| Random forest | Averages 200 different trees | Does averaging fix the weakness of a single tree? |
| Gradient boosting (sklearn, LightGBM, XGBoost) | Many small trees, each fixing the errors left by the ones before | Does correcting errors step by step beat averaging? Three versions show whether the result depends on the library |
| SVM | A smooth curve that ignores very small errors | Is the price a smooth curve instead of steps? |
| Formula + small trees | The formula guesses first, then small trees fix what it missed | Is the price mostly a formula plus small corrections? |
| Ensembles | Average the guesses of several models | Do different models cancel out each other's errors? |

## What we compare inside each method

For each method we change the settings that control how much detail it can learn. Too little detail
misses real patterns. Too much detail memorizes the training loads and fails on new ones.

| Method | Settings compared | Why these settings | Best setting | Jul-Aug miss, best to worst setting |
|---|---|---|---|---|
| Linear regression | Inputs alone, or combined in groups of up to 2 or 3 | Inputs can work together, such as distance with truck type | Up to 3 | $76.9 to $82.4 |
| Nearest neighbors | 5, 10, 20 or 40 similar loads | Few loads give noisy guesses; many blur real differences | 40 loads | $82.6 to $95.4 |
| Decision tree | At least 5, 15, 30 or 60 loads per final group | Small groups memorize single loads | 60 loads | $91.2 to $114.5 |
| Random forest | At least 1, 3 or 8 loads per group; 40% or 70% of inputs per question | Seeing fewer inputs makes the trees differ, so averaging helps more | 3 loads, 40% | $81.9 to $83.6 |
| Gradient boosting (sklearn) | 600 to 1,500 trees; 4 to 31 groups per tree | Many simple trees against fewer detailed trees | 1,500 trees, 4 groups | $75.0 to $77.0 |
| LightGBM | Same as above | Same as above | 1,500 trees, 4 groups | $74.9 to $77.0 |
| XGBoost | 600 to 1,500 trees; 2 to 6 questions deep | Same idea; this library limits depth instead of groups | 1,500 trees, depth 2 | $74.3 to $78.1 |
| SVM | Penalty for errors (C) 0.3 to 10; reach of each load (gamma) | Together they control how much the curve can bend | C=10, gamma=0.01 | $79.7 to $91.2 |
| Formula + small trees | 300 to 1,500 trees; 4 to 15 groups per tree | The formula does most of the work, so only small trees are tried | 1,500 trees, 4 groups | $74.1 to $74.5 |

SVM is slow, so its settings are chosen on a sample of 15,000 loads. Its best setting then learns from
all the loads. The ensembles have no settings: one uses five models fixed in advance, the other uses the
three best methods on Jul-Aug.

## Results

| Rank | Method | Sep-Oct miss | Average % off | New cities miss |
|---|---|---|---|---|
| 1 | Ensemble: top 3 on Jul-Aug | $61.4 | 1.78% | $95.9 |
| 2 | Formula + small trees | $61.5 | 1.77% | $95.5 |
| 3 | XGBoost | $61.8 | 1.79% | $101.1 |
| 4 | Gradient boosting (sklearn) | $62.0 | 1.81% | $96.5 |
| 5 | Ensemble: three boosting models, forest and SVM | $62.1 | 1.78% | $96.2 |
| 6 | LightGBM | $62.1 | 1.81% | $96.3 |
| 7 | Linear regression | $63.5 | 1.84% | $96.6 |
| 8 | SVM | $64.3 | 1.84% | $97.1 |
| 9 | Random forest | $69.8 | 1.98% | $101.0 |
| 10 | Nearest neighbors | $71.1 | 2.31% | $103.6 |
| 11 | Decision tree | $78.9 | 2.43% | $109.8 |

What this tells us:

- **The price is mostly a formula.** Linear regression with combined inputs is only about $2 behind the best.
- **Simple trees beat detailed trees.** Every boosting method did best with its smallest trees.
- **Copying similar loads is weaker.** Nearest neighbors, the single tree and the forest are the bottom three.
- **The top six are almost tied**, within $0.70 of each other. Sep-Oct picks the winner, so the real miss on new months may
  be somewhat higher.

The full table is in `results/final_comparison.csv`.

## Files

| Path | What it is |
|---|---|
| `train_and_compare.py` | Cleaning, training, comparison and winner |
| `results/final_comparison.csv` | Ranked results |
| `data/` | Assessment data |
| `score.py` | Assessment format checker and chart maker (unchanged) |
| `docs/` | Assessment instructions |
