from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer

DATA = Path(__file__).parent / "data"
SMOOTH = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
LINEAR = ["market_index", "trend", "is_flatbed", "is_reefer", "quarter_end", "quarter_end_ramp",
          "quarter_end_flatbed", "quarter_end_reefer"]


def load(name):
    return pd.read_csv(DATA / name, parse_dates=["date"])


def drop_bad_prices(df):
    return df[(df.posted_rate / df.distance).between(1, 4.5)]


def add_features(df):
    df = df.copy()
    df["weight"] = df.weight.abs().fillna(31_400)
    df["market_index"] = df.market_index.fillna(df.groupby("date").market_index.transform("median"))
    df["log_distance"] = np.log(df.distance)
    df["trend"] = (df.date - pd.Timestamp("2025-01-01")).dt.days / 365
    df["is_flatbed"] = (df.equipment == "Flatbed").astype(float)
    df["is_reefer"] = (df.equipment == "Reefer").astype(float)
    df["quarter_end"] = (df.date.dt.month % 3 == 0).astype(float)
    df["quarter_end_ramp"] = df.quarter_end * df.date.dt.day / 31
    df["quarter_end_flatbed"] = df.quarter_end * df.is_flatbed
    df["quarter_end_reefer"] = df.quarter_end * df.is_reefer
    df["lane"] = df.pickup + ">" + df.delivery
    return df


class RateModel:
    def __init__(self):
        features = make_column_transformer(
            (SplineTransformer(n_knots=8, knots="quantile", extrapolation="linear"), ["log_distance"]),
            (SplineTransformer(n_knots=8, extrapolation="linear"), ["weight"]),
            (SplineTransformer(n_knots=4, extrapolation="linear"), SMOOTH),
            ("passthrough", LINEAR),
            (OneHotEncoder(handle_unknown="ignore"), ["pickup", "delivery", "lane"]),
        )
        self.pipeline = make_pipeline(features, Ridge(alpha=4))

    def fit(self, df):
        df = drop_bad_prices(df)
        self.pipeline.fit(add_features(df), np.log(df.posted_rate / df.distance))
        return self

    def predict(self, df):
        return np.exp(self.pipeline.predict(add_features(df))) * df.distance.to_numpy()
