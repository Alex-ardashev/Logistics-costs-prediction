# Logistics cost prediction

This Databricks notebook predicts the final logistics cost of an order from its value, destination, items and suppliers. It compares XGBoost with the original cost estimate on orders where both predictions are available.

## Run the notebook

1. Open [New Compass training script.py](New%20Compass%20training%20script.py) in a Databricks ML runtime with MLflow, Optuna, XGBoost, pandas and scikit-learn installed.
2. Map the example `source` tables to your data. The aggregated rows must fit in driver memory. No transaction data is included.
3. Leave `DEPLOY = False` and run the notebook. Inspect the metrics and saved pipeline in MLflow.

## Evaluate the model

The notebook splits unique order dates into roughly 60% training, 20% validation and 20% testing. Optuna selects parameters on validation RMSE. The final model trains on the first two periods and scores the latest period once.

Compare `model_rmse_with_estimate` with `baseline_rmse`. Lower is better. Check `estimate_coverage` to see what share of test orders had an estimate. Overall test RMSE and MAPE include orders without estimates.

The example assumes one active supplier match per product. Multiple matches can inflate quantities. For historical backtests, use supplier and product information available at order creation and only train on costs finalized before each cutoff.

## Serving

The saved pipeline accepts numeric order aggregates and the original destination country and city strings. See the MLflow input example for the exact schema. Clients using the previous hashed locations or delivery duration need to update their inputs.

To publish a reviewed run, set the Unity Catalog model name and existing endpoint, then set `DEPLOY = True` and run only the deployment cell in the same session. This updates the endpoint configuration and Production alias. Check endpoint readiness in Databricks.

## Monitor prediction quality

Run the dashboard locally from the repository root with Python 3.11 or later.

```bash
python -m pip install "streamlit>=1.42,<2" pandas numpy
python -m streamlit run dashboard.py
```

The demo simulates larger orders and rising errors. Upload a CSV to replace it. To try the notebook's held-out orders, run this after training and download the resulting file from your workspace.

```python
report = X_test.copy()
report["created_date"] = test["created_date"]
report["predicted_cost"] = model.predict(X_test)
report["actual_cost"] = y_test
report.to_csv("orders.csv", index=False)
```

For production, log the prediction and inputs at order creation. Join final costs by transaction ID, then remove IDs before exporting. Use one row per order, a single model version and one currency. Leave pending costs blank. All extra columns are treated as features. Keep the same reference dates across uploads.

- Supply at least 42 days. The first 28 days establish normal error. The chart starts with the next seven-day window and ignores trailing partial weeks. Include data through the last fully observed day.
- The default recommendation is to train a challenger when both latest weeks exceed reference RMSE by more than 20%. Each week and the reference period need at least 50 known costs and 80% coverage. Check for late or biased labels before acting.
- Drift compares feature shares in the reference and latest two weeks using total variation distance. Numeric features with more than ten reference values use reference quintile bins. Missing values count separately. A score of 0.20 prompts investigation.
- These thresholds are starting points. Calibrate them against historical fluctuations and business costs. The dashboard reads snapshots and never triggers training or deployment.
