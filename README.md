# Freight rate prediction

## What this repo is about

A shipper pays a truck company to move a load from one city to another. The price depends on things like
the distance, the type of truck and the weight. This repo trains a machine learning model that learns from
past loads and predicts the price of new ones.

It is a solution to the Spotter Machine Learning Engineer assessment.

## Purpose

The goal, from the [assessment instructions](docs/Freight_Rate_ML_Assessment.pdf):

1. Use the loads with known prices (`data/train_test.csv`) to build a model. How to clean the data, choose the inputs,
   split the data and check the model is our decision.
2. Run the trained model on all 12,000 loads in `data/validation.csv` and save the predicted prices in
   `validation_predictions.csv`.

The repo also makes a small chart of the predicted price for each day in December. It uses one fixed load from
`data/december_chart_inputs.csv` (Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb) and changes only the date.

## The data

One row is one truck load.

| File | Loads | Dates | Has the price? |
|---|---|---|---|
| `data/train_test.csv` | 48,000 | Jan-Oct 2025 | Yes, we learn from it |
| `data/validation.csv` | 12,000 | Nov-Dec 2025 | No, we predict it |

| Column | Meaning | Used by the model? |
|---|---|---|
| `load_id` | Name of the load | No, it is only a label |
| `pickup`, `delivery` | Start and end city | No, the coordinates are used instead |
| `pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon` | Map coordinates of both cities | Yes |
| `distance` | Miles | Yes |
| `equipment` | Truck type: Dry Van, Reefer (cooled) or Flatbed (open) | Yes |
| `weight` | Pounds | Yes, after cleaning |
| `date` | Date of the load | Only the weekday |
| `market_index` | A market level number, not explained in the files | No |
| `quote_signal` | Looks like a price per mile hint | No |
| `posted_rate` | Price in dollars | This is what we predict |

## How we solve it

```
raw loads -> 1. clean -> 2. choose inputs -> 3. predict price per mile -> 4. compare methods -> best method
```

### 1. Clean the data

| Problem | Jan-Oct loads | What we do | Why |
|---|---|---|---|
| Negative weight | 292 | Remove the minus sign | Without the sign, these weights look like the normal ones |
| Missing weight | 300 | Do not train on them. When predicting, use the median weight | Every load we predict still needs a price |
| Strange price, more than 2x away from similar loads | About 1.4% | Do not train on them | A few extreme prices would pull the model away from normal prices |

### 2. Choose the inputs

- **Coordinates, not city names.** 8 cities in the Nov-Dec loads never appear in Jan-Oct. A name the model has
  never seen tells it nothing, but a position on the map does.
- **Weekday, not month or day of the year.** The weekday lowered the error on both later-month tests. Month and day of
  the year raised it.
- **No `quote_signal`.** It follows the price per mile in some months, moves the opposite way in others, and is noise
  in the rest. A model that trusts it would fail when it changes again.
- **No `market_index`.** It helped a little on Jul-Aug but made Sep-Oct much worse.

### 3. Predict the price per mile

The model predicts the price per mile, and we multiply it by the distance. Short and long loads are then on the same
scale, which is easier to learn. The model works with the logarithm of the price per mile, so an error of 5% counts
the same for a cheap load and an expensive one.

### 4. Compare methods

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

#### Why these methods

Each method tests a different idea about how prices work. They go from simple to complex, so we can see
whether extra complexity earns its place.

| Method | How it guesses | Question it answers |
|---|---|---|
| Linear regression | One formula: each input raises or lowers the price per mile | Is a simple formula enough? This is the baseline |
| Nearest neighbors | Averages the most similar past loads | Is it enough to look up similar loads? |
| Decision tree | A chain of yes/no questions | Do simple if/then rules explain the price? |
| Random forest | Averages 200 different trees | Does averaging fix the weakness of a single tree? |
| Gradient boosting (sklearn, LightGBM, XGBoost) | Many small trees, each fixing the errors left by the ones before | Does correcting errors step by step beat averaging? Three versions show whether the result depends on the library |
| SVM | A smooth curve that ignores very small errors | Is the price a smooth curve instead of steps? |
| Formula + small trees | The formula guesses first, then small trees fix what it missed | Is the price mostly a formula plus small corrections? |
| Ensembles | Average the guesses of several models | Do different models cancel out each other's errors? |

#### What we compare inside each method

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
all the loads.

An ensemble is not one model. It runs several complete models and averages their prices, so it has no settings of its own:

- **Top 3 on Jul-Aug**: the three methods with the lowest Jul-Aug miss (Formula + small trees, XGBoost and LightGBM).
- **Three boosting models, forest and SVM**: five models fixed in advance (XGBoost, LightGBM, gradient boosting
  (sklearn), random forest and SVM).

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

The ranking uses the dollar miss (RMSE), where big misses count extra. The average % off counts every load equally, so
the two scores can put close methods in a different order.

What this tells us:

- **The price is mostly a formula.** Linear regression with combined inputs is only about $2 behind the best.
- **Simple trees beat detailed trees.** Every boosting method did best with its smallest trees.
- **Copying similar loads is weaker.** Nearest neighbors, the single tree and the forest are the bottom three.
- **The top six are almost tied**, within $0.70 of each other. Sep-Oct picks the winner, so the real miss on new months may
  be somewhat higher.

The full table is in `results/final_comparison.csv`.

## Final model

We chose **Formula + small trees**. It is practically tied with the first place ($61.5 against $61.4), but it is one model
instead of an average of three, so it is simpler to run and explain.

It works in two steps:

1. **The formula** is linear regression, a standard method built into the sklearn library. We chose the inputs and let them
   work in pairs, such as distance with truck type. The computer found the number to multiply each one by.
2. **The small trees** correct the formula. A tree is a short list of yes/no questions that sorts loads into groups and
   gives each group a small correction. Each tree has only 4 groups and learns from the errors that are still left.

The formula alone misses by $67.3 on Sep-Oct. With the trees, the miss falls to $61.5.

One real September load (Los Angeles to El Paso, 616.2 miles, Dry Van, 23,863 lb):

| Step | Result |
|---|---|
| Formula guess | $2.146 per mile |
| All tree corrections together | -2.3% |
| Corrected price per mile | $2.096 per mile |
| Multiply by 616.2 miles | **$1,291** |
| Real price | $1,273 |

```
TRAIN    48,000 loads, Jan-Oct
             |  clean: fix negative weights, leave out missing weights and strange prices
             v
         47,026 loads
             |  inputs: distance, coordinates, truck type, weight, weekday
             v
         formula learns the price per mile
             |  what the formula got wrong
             v
         1,500 small trees learn to correct it

PREDICT  new load -> same inputs -> formula guess, adjusted by the trees = price per mile -> x distance = price
```

The final model learns from all the cleaned Jan-Oct loads, so it also uses the most recent months.

The December chart file has city names but no coordinates, so each city's coordinates come from the training loads.

![Predicted price for each day in December](scorer_results/candidate_december.png)

Strange prices cannot be predicted: nothing in the data shows which loads will have one. With them included, the
Sep-Oct miss is about $631 instead of $61.5.

## Files

| Path | What it is |
|---|---|
| `train_and_compare.py` | Cleaning, training, comparison and winner |
| `predict.py` | Trains the final model and makes the predictions |
| `validation_predictions.csv` | Predicted prices for the 12,000 loads |
| `december_predictions.csv` | Predicted prices for the 31 December days |
| `scorer_results/candidate_december.png` | December chart |
| `results/final_comparison.csv` | Ranked results |
| `data/` | Assessment data |
| `score.py` | Assessment format checker and chart maker (unchanged) |
| `docs/` | Assessment instructions and the Word report |

## How to run

Python 3.13 was used.

```bash
python -m venv .venv
.venv/Scripts/activate            # Mac or Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python train_and_compare.py       # train every model, compare them, show the winner
python predict.py                 # train the final model and save the predictions
python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
```

`predict.py` works on its own; the comparison does not have to run first. The last command checks both files and draws the
chart.

Comparison results are saved as they finish, so a rerun continues where it stopped. Add `--fresh` to start again.
