"""Train every model, compare them, and show the winner.

    python train_and_compare.py            do everything
    python train_and_compare.py --fresh    forget saved results and start again

1. Clean the data and split it by time.
2. Tune: every model tries several settings; the best setting is chosen on Jul-Aug.
3. Compare: each model's best setting is scored on Sep-Oct. The lowest miss wins.
4. Extra checks (20/10 split, new cities) are shown but do not pick the winner.

Every result is saved in results/tuning as it finishes, so a rerun continues where it stopped.
Use --fresh after changing the data or a model.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

OUT = Path("results/tuning")
TUNE, FINAL, EXTRA = "jul_aug", "sep_oct", ["days20_10", "new_cities"]
JOBS = 3
SVM_TUNE_ROWS = 15_000  # settings are chosen on a sample; the winner is refitted on all rows


COORDS = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]


def features(d, typical_weight):
    x = d[["distance", *COORDS]].copy()
    x["log_distance"] = np.log(d.distance)
    x["weight"] = d.weight.abs().fillna(typical_weight)  # negative weights are sign errors
    x["reefer"] = (d.equipment == "Reefer").astype(float)
    x["flatbed"] = (d.equipment == "Flatbed").astype(float)
    return x


def strange_prices(d):
    """Price more than 2x away from what a model trained on OTHER rows expects."""
    x, y = features(d, d.weight.abs().median()), np.log(d.posted_rate / d.distance)
    p = np.zeros(len(d))
    for a, b in KFold(4, shuffle=True, random_state=0).split(d):
        m = LGBMRegressor(objective="l1", n_estimators=200, n_jobs=JOBS, verbosity=-1, random_state=0)
        p[b] = m.fit(x.iloc[a], y.iloc[a]).predict(x.iloc[b])
    return (y - p).abs().to_numpy() > np.log(2)


def inputs(d, typical_weight):
    """Everything the model sees: the load features plus the weekday."""
    x = features(d, typical_weight)
    for k in range(1, 7):
        x[f"weekday_{k}"] = (d.date.dt.dayofweek == k).astype(float)
    return x


def clean(d):
    """Training rows only: drop missing weights and strange prices."""
    d = d[d.weight.notna()]
    return d[~strange_prices(d)]


def split(d, name):
    month, day = d.date.dt.month, d.date.dt.day
    if name == "days20_10":
        return day <= 20, day > 20
    if name == "jul_aug":
        return month <= 6, month.isin([7, 8])
    if name == "sep_oct":
        return month <= 8, month >= 9
    hidden = np.random.default_rng(0).choice(sorted(d.pickup.unique()), 8, replace=False)
    touches = d.pickup.isin(hidden) | d.delivery.isin(hidden)
    return ~touches, touches


def poly(degree):
    return make_pipeline(StandardScaler(), PolynomialFeatures(degree, include_bias=False), StandardScaler(),
                         LinearRegression())


def neighbors(k):
    return make_pipeline(StandardScaler(), KNeighborsRegressor(k, weights="distance", n_jobs=JOBS))


def tree(leaf):
    return DecisionTreeRegressor(min_samples_leaf=leaf, random_state=0)


def forest(leaf, share):
    return RandomForestRegressor(200, min_samples_leaf=leaf, max_features=share, n_jobs=JOBS, random_state=0)


def hgb(trees, leaves):
    return HistGradientBoostingRegressor(max_iter=trees, max_leaf_nodes=leaves, learning_rate=0.05,
                                         min_samples_leaf=40, early_stopping=False, random_state=0)


def lgbm(trees, leaves):
    return LGBMRegressor(n_estimators=trees, num_leaves=leaves, learning_rate=0.05, min_child_samples=40,
                         n_jobs=JOBS, verbosity=-1, random_state=0)


def xgb(trees, depth):
    return XGBRegressor(n_estimators=trees, max_depth=depth, learning_rate=0.05, min_child_weight=20, subsample=0.8,
                        colsample_bytree=0.8, n_jobs=JOBS, random_state=0)


def svm(c, gamma):
    return make_pipeline(StandardScaler(), SVR(C=c, gamma=gamma, epsilon=0.02, cache_size=500))


class FormulaThenTrees:
    """A formula makes the first guess; small trees learn what it got wrong."""

    def __init__(self, trees, leaves):
        self.formula, self.trees = poly(2), hgb(trees, leaves)

    def fit(self, x, y):
        self.formula.fit(x, y)
        self.trees.fit(x, y - self.formula.predict(x))
        return self

    def predict(self, x):
        return self.formula.predict(x) + self.trees.predict(x)


LEAF_GRID = ((600, 4), (1500, 4), (600, 8), (1500, 8), (600, 15), (800, 31))
GRID = {
    "Linear regression": {f"combinations of {k}": (poly, (k,)) for k in (1, 2, 3)},
    "Nearest neighbors": {f"{k} neighbors": (neighbors, (k,)) for k in (5, 10, 20, 40)},
    "Decision tree": {f"min {k} loads per group": (tree, (k,)) for k in (5, 15, 30, 60)},
    "Random forest": {f"min {k} loads, {s:.0%} of columns": (forest, (k, s))
                      for k, s in ((1, .4), (3, .4), (3, .7), (8, .7))},
    "LightGBM": {f"{t} trees, {k} groups": (lgbm, (t, k)) for t, k in LEAF_GRID},
    "XGBoost": {f"{t} trees, depth {k}": (xgb, (t, k))
                for t, k in ((600, 2), (1500, 2), (600, 3), (1500, 3), (600, 4), (800, 6))},
    "Gradient boosting (sklearn)": {f"{t} trees, {k} groups": (hgb, (t, k)) for t, k in LEAF_GRID},
    "Formula + small trees": {f"{t} trees, {k} groups": (FormulaThenTrees, (t, k))
                              for t, k in ((300, 4), (600, 4), (1500, 4), (300, 8), (600, 8), (600, 15))},
    "SVM": {f"C={c}, gamma={g}": (svm, (c, g))
            for c, g in ((.3, "scale"), (1, "scale"), (3, "scale"), (1, .03), (3, .03), (10, .01))},
}


def slug(s):
    return "".join(c if c.isalnum() else "-" for c in s)


def prep():
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv("data/train_test.csv", parse_dates=["date"])
    odd = strange_prices(d)
    for name in [TUNE, FINAL, *EXTRA]:
        tr, te = split(d, name)
        a = clean(d[tr])  # strange prices are judged from training rows only
        b = d[te]
        typical = a.weight.abs().median()

        pd.to_pickle(dict(x=inputs(a, typical), y=np.log(a.posted_rate / a.distance), xt=inputs(b, typical),
                          distance=b.distance.to_numpy(), price=b.posted_rate.to_numpy(), odd=odd[te.to_numpy()]),
                     OUT / f"prep_{name}.pkl")
        print(name, f"train {len(a):,} test {len(b):,}", flush=True)


def scores(p, guess):
    e, ok = guess - p["price"], ~p["odd"]
    return dict(rmse=np.sqrt(np.mean(e[ok] ** 2)), rmse_all=np.sqrt(np.mean(e ** 2)),
                pct=np.mean(np.abs(e[ok]) / p["price"][ok]) * 100)


def evaluate(family, setting, name, rows=None):
    f = OUT / f"{slug(family)}__{slug(setting)}__{name}.csv"
    if not f.exists():
        p = pd.read_pickle(OUT / f"prep_{name}.pkl")
        make, args = GRID[family][setting]
        i = np.random.default_rng(0).permutation(len(p["x"]))[:rows]
        t0 = time.time()
        guess = np.exp(make(*args).fit(p["x"].iloc[i], p["y"].iloc[i]).predict(p["xt"])) * p["distance"]
        np.save(f.with_suffix(".npy"), guess)
        pd.DataFrame([dict(family=family, setting=setting, split=name, **scores(p, guess),
                           seconds=time.time() - t0)]).to_csv(f, index=False)
    r = pd.read_csv(f).iloc[0]
    print(f"{family:28s} {setting:32s} {name:10s} {r.rmse:7.1f} {r.pct:5.2f}% {r.seconds:5.0f}s", flush=True)
    return r


def run(family):
    n, rows = (4, SVM_TUNE_ROWS) if family == "SVM" else (1, None)
    tuned = Parallel(n)(delayed(evaluate)(family, s, TUNE, rows) for s in GRID[family])
    best = min(tuned, key=lambda r: r.rmse).setting
    Parallel(n)(delayed(evaluate)(family, best, s) for s in [FINAL, *EXTRA])


def summary():
    r = pd.concat([pd.read_csv(f) for f in OUT.glob("*__*.csv")])
    best = r[r.split == TUNE].sort_values("rmse").drop_duplicates("family").set_index("family").setting
    # ensemble members are fixed in advance or chosen on Jul-Aug, never on Sep-Oct
    top3 = list(best.index[:3])
    groups = {"Ensemble: boosting x3 + forest + SVM": ["LightGBM", "XGBoost", "Gradient boosting (sklearn)",
                                                       "Random forest", "SVM"],
              "Ensemble: top 3 on Jul-Aug": top3}
    print("top 3 on Jul-Aug:", top3)
    rows = []
    for family, setting in best.items():
        mine = r[(r.family == family) & (r.setting == setting)].set_index("split")
        rows.append(dict(model=family, setting=setting, **mine.rmse.to_dict(), pct_sep_oct=mine.pct[FINAL]))
    for g, members in groups.items():
        row = dict(model=g, setting="average")
        for n in [TUNE, FINAL, *EXTRA]:
            p = pd.read_pickle(OUT / f"prep_{n}.pkl")
            guesses = [np.load(OUT / f"{slug(m)}__{slug(best[m])}__{n}.npy") for m in members]
            s = scores(p, np.mean(guesses, axis=0))
            row[n] = s["rmse"]
            if n == FINAL:
                row["pct_sep_oct"] = s["pct"]
        rows.append(row)
    t = pd.DataFrame(rows).sort_values(FINAL).round(2)
    t.to_csv("results/final_comparison.csv", index=False)
    t.insert(0, "rank", range(1, len(t) + 1))
    print("\nAverage miss in dollars (RMSE, strange prices left out). Lower is better.")
    print(t.to_string(index=False))
    w = t.iloc[0]
    print(f"\nWINNER: {w.model} ({w.setting})")
    print(f"Sep-Oct miss: ${w[FINAL]:.1f} RMSE, {w.pct_sep_oct:.2f}% of the price on average")


# each group runs in its own process; together they use about 13 processor threads
GROUPS = [["SVM"], ["Linear regression", "Nearest neighbors", "Decision tree", "Random forest"],
          ["LightGBM", "XGBoost"], ["Gradient boosting (sklearn)", "Formula + small trees"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fresh", action="store_true", help="forget saved results and start again")
    ap.add_argument("--only", nargs="+", choices=list(GRID), help=argparse.SUPPRESS)  # used by the child processes
    args = ap.parse_args()
    if args.only:
        for family in args.only:
            run(family)
        return
    if args.fresh:
        for f in [*OUT.glob("prep_*.pkl"), *OUT.glob("*__*.csv"), *OUT.glob("*__*.npy")]:
            f.unlink()
    if not all((OUT / f"prep_{n}.pkl").exists() for n in [TUNE, FINAL, *EXTRA]):
        print("Cleaning and splitting the data", flush=True)
        prep()
    print("Training. Columns: model, setting, test, RMSE in dollars, average % miss, time", flush=True)
    jobs = [subprocess.Popen([sys.executable, __file__, "--only", *g], env={
        **os.environ, "LOKY_MAX_CPU_COUNT": "4", "OMP_NUM_THREADS": "1" if g == ["SVM"] else str(JOBS)}) for g in GROUPS]
    if any([j.wait() for j in jobs]):  # a list, so every job is waited for
        sys.exit("A training job failed; see the error above. Finished results are saved.")
    summary()


if __name__ == "__main__":
    main()
