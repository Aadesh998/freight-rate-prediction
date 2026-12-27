import pandas as pd

from freight_model import DATA, SMOOTH, RateModel, load


def add_december_inputs(december, validation):
    lane = validation[(validation.pickup == "Lexington") & (validation.delivery == "Fort Wayne")].iloc[0]
    daily_index = validation.groupby("date").market_index.median()
    return december.assign(**lane[SMOOTH], market_index=december.date.map(daily_index))


def main():
    model = RateModel().fit(load("train-test.csv"))
    validation = load("validation.csv")

    rates = pd.Series(model.predict(validation), validation.load_id)
    template = pd.read_csv(DATA / "validation-predictions-template.csv")
    template["predicted_rate"] = template.load_id.map(rates).round(2)
    template.to_csv("validation_predictions.csv", index=False)

    december = load("december-chart-inputs.csv")
    december["predicted_rate"] = model.predict(add_december_inputs(december, validation)).round(2)
    december.to_csv("december_chart_inputs.csv", index=False)
    print(f"Wrote {len(template):,} validation and {len(december)} December predictions.")


if __name__ == "__main__":
    main()
