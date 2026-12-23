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

1. **Tune:** each model tries several settings on Jul-Aug, after learning from Jan-Jun.
2. **Compare:** each model's best setting is scored on Sep-Oct, after learning from Jan-Aug.
3. **Extra checks:** last days of each month, and cities the model has never seen.

The ranked table is in `results/final_comparison.csv`. Scores are RMSE in dollars, without the
roughly 1.4% of loads whose price is more than 2x away from what similar loads cost.

## Files

| Path | What it is |
|---|---|
| `train_and_compare.py` | Cleaning, training, comparison and winner |
| `results/final_comparison.csv` | Ranked results |
| `data/` | Assessment data |
| `score.py` | Assessment format checker and chart maker (unchanged) |
| `docs/` | Assessment instructions |
