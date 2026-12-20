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
