import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split

from freight_model import SMOOTH, RateModel, add_features, drop_bad_prices, load

BOOST = ["log_distance", "weight", "is_flatbed", "is_reefer", "market_index", "trend", "quarter_end", *SMOOTH]


class Baseline:
    bins = [0, 100, 150, 250, 400, 700, 1200, 2000, np.inf]

    def keys(self, df):
        return pd.MultiIndex.from_arrays([pd.cut(df.distance, self.bins, labels=False), df.equipment])

    def fit(self, df):
        df = drop_bad_prices(df)
        self.table = (df.posted_rate / df.distance).groupby(self.keys(df)).median()
        return self

    def predict(self, df):
        return self.table.reindex(self.keys(df)).to_numpy() * df.distance.to_numpy()


class Boosting:
    def __init__(self, extra=()):
        self.columns = BOOST + list(extra)

    def fit(self, df):
        df = drop_bad_prices(df)
        self.model = HistGradientBoostingRegressor(max_iter=300, random_state=0)
        self.model.fit(add_features(df)[self.columns], np.log(df.posted_rate / df.distance))
        return self

    def predict(self, df):
        return np.exp(self.model.predict(add_features(df)[self.columns])) * df.distance.to_numpy()


def score(model, train, test):
    error = pd.Series(np.abs(model.fit(train).predict(test) - test.posted_rate.to_numpy()), test.index)
    clean = drop_bad_prices(test).index
    return {"MAE $": error[clean].mean(), "MAPE %": (error / test.posted_rate)[clean].mean() * 100,
            "MAE $ all rows": error.mean()}


MODELS = {"Baseline median": Baseline, "Boosting": Boosting,
          "Boosting + quote_signal": lambda: Boosting(["quote_signal"]), "Final ridge": RateModel}


def main():
    data = load("train-test.csv")
    month = data.date.dt.month
    splits = {"random 80/20 (misleading)": train_test_split(data, test_size=0.2, random_state=0)}
    for last in (6, 7, 8):
        splits[f"train to month {last}, test {last + 1}-{last + 2}"] = (
            data[month <= last], data[month.isin([last + 1, last + 2])])
    train, test = splits["train to month 8, test 9-10"]
    hidden = pd.Series(sorted(data.pickup.unique())).sample(8, random_state=0)
    touches = lambda df: df.pickup.isin(hidden) | df.delivery.isin(hidden)
    splits["months 9-10, 8 hidden cities only"] = (train[~touches(train)], test[touches(test)])

    rows = [{"split": s, "model": m, **score(make(), *pair)}
            for s, pair in splits.items() for m, make in MODELS.items()]
    table = pd.DataFrame(rows).round(2)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
