# Freight Rate Prediction

Predicts the price of a truckload from its route, distance, equipment, weight, date and market index.
The approach and results are in `report.docx`.

## Run

Needs Python 3.11 or newer; no GPU. Run from the repository root:

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python backtest.py      # model comparison
python predict.py       # -> validation_predictions.csv, december_chart_inputs.csv
python data/score.py --predictions validation_predictions.csv --december-predictions december_chart_inputs.csv
```

## Files

| File | Purpose |
|---|---|
| `freight_model.py` | Cleaning, features and the final model |
| `backtest.py` | Time-based comparison against a baseline and gradient boosting |
| `predict.py` | Trains on all labelled data and writes both prediction files |
| `data/` | Original assessment files, unchanged |
