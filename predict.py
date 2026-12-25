"""Train the final model on all cleaned Jan-Oct loads and predict the Nov-Dec loads.

    python predict.py

Final model: "Formula + small trees". A formula guesses the price per mile first, then
1,500 small trees correct what the formula missed.

Writes validation_predictions.csv and december_predictions.csv.
"""
import numpy as np
import pandas as pd

from train_and_compare import FormulaThenTrees, clean, inputs

TREES, GROUPS = 1500, 4  # best setting on Jul-Aug, see results/final_comparison.csv


def train(loads):
    """Return a function that prices new loads."""
    loads = clean(loads)
    typical_weight = loads.weight.abs().median()
    model = FormulaThenTrees(TREES, GROUPS).fit(inputs(loads, typical_weight), np.log(loads.posted_rate / loads.distance))
    print(f"trained on {len(loads):,} loads, typical weight {typical_weight:,.0f} lb", flush=True)
    return lambda new: np.exp(model.predict(inputs(new, typical_weight))) * new.distance


def add_coordinates(d, known):
    """The December file has city names only; take each city's position from the known loads."""
    city = known.groupby("pickup")[["pickup_lat", "pickup_lon"]].first()
    for side in ("pickup", "delivery"):
        for axis in ("lat", "lon"):
            d[f"{side}_{axis}"] = d[side].map(city[f"pickup_{axis}"])
    return d


def main():
    known = pd.read_csv("data/train_test.csv", parse_dates=["date"])
    price = train(known)

    new = pd.read_csv("data/validation.csv", parse_dates=["date"])
    template = pd.read_csv("data/validation_predictions_template.csv")
    template["predicted_rate"] = template.load_id.map(price(new).round(2).set_axis(new.load_id))
    template[["load_id", "predicted_rate"]].to_csv("validation_predictions.csv", index=False)

    december = pd.read_csv("data/december_chart_inputs.csv")
    dated = add_coordinates(december.assign(date=pd.to_datetime(december.date)), known)
    december["predicted_rate"] = price(dated).round(2)
    december.to_csv("december_predictions.csv", index=False)
    print(f"saved {len(template):,} load predictions and {len(december)} December predictions")


if __name__ == "__main__":
    main()
