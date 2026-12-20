# Databricks notebook source
# MAGIC %md # Predict logistics costs at order creation

# COMMAND ----------

import mlflow
import optuna
import pandas as pd
from mlflow.deployments import get_deploy_client
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

MODEL_NAME = "generic_catalog.ml_schema.xgb_best_model"
ENDPOINT = "cost_prediction_endpoint"
DEPLOY = False
SEED = 42

mlflow.set_registry_uri("databricks-uc")
mlflow.autolog(disable=True)

# COMMAND ----------

# MAGIC %md ## Build one row per completed transaction

# COMMAND ----------

query = """
WITH transactions AS (
    SELECT
        t.id AS transaction_id,
        CAST(t.created_date AS DATE) AS created_date,
        t.total_amount AS transaction_total,
        t.estimated_cost AS estimated_cost,
        t.destination_country,
        t.destination_city
    FROM source.transactions t
    WHERE t.created_date >= '2023-01-01'
      AND t.status = 'Completed'
),

suppliers AS (
    SELECT
        s.id AS supplier_id,
        s.city AS supplier_city,
        s.country AS supplier_country
    FROM source.suppliers s
    WHERE s.active = true
),

items AS (
    SELECT
        i.transaction_id,
        i.quantity,
        i.unit_price,
        i.product_id,
        s.supplier_id,
        s.supplier_city AS city,
        s.supplier_country AS country,
        p.units_per_container,
        i.quantity / NULLIF(p.containers_per_shipment, 0) AS shipment_share
    FROM source.transaction_items i
    JOIN source.supplier_products sp ON i.product_id = sp.product_id
    JOIN suppliers s ON sp.supplier_id = s.supplier_id
    JOIN source.products p ON i.product_id = p.id
),

agg_items AS (
    SELECT
        transaction_id,
        SUM(shipment_share) AS total_shipment_share,
        AVG(shipment_share) AS avg_shipment_share,
        AVG(units_per_container) AS avg_units_per_container,
        SUM(units_per_container) AS total_units_per_container,
        AVG(quantity) AS avg_quantity,
        SUM(quantity) AS total_quantity,
        AVG(unit_price) AS avg_unit_price,
        COUNT(DISTINCT supplier_id) AS num_suppliers,
        COUNT(DISTINCT city) AS num_cities,
        COUNT(DISTINCT country) AS num_countries,
        COUNT(DISTINCT product_id) AS num_products
    FROM items
    GROUP BY transaction_id
),

actual_costs AS (
    SELECT
        e.transaction_id,
        SUM(e.actual_cost) AS actual_cost
    FROM source.events e
    WHERE e.status = 'Completed'
    GROUP BY e.transaction_id
    HAVING SUM(e.actual_cost) > 0
)

SELECT
    t.*,
    ai.total_shipment_share,
    ai.avg_shipment_share,
    ai.avg_units_per_container,
    ai.total_units_per_container,
    ai.avg_quantity,
    ai.total_quantity,
    ai.avg_unit_price,
    ai.num_suppliers,
    ai.num_cities,
    ai.num_countries,
    ai.num_products,
    ac.actual_cost
FROM transactions t
JOIN agg_items ai ON t.transaction_id = ai.transaction_id
JOIN actual_costs ac ON t.transaction_id = ac.transaction_id
"""

data = spark.sql(query).toPandas()

# COMMAND ----------

# MAGIC %md ## Reserve the latest dates for testing

# COMMAND ----------

LOCATIONS = ["destination_country", "destination_city"]


def split_by_date(frame):
    """Keep transactions from the same day together."""
    days = pd.to_datetime(frame["created_date"]).dt.normalize()
    dates = days.dropna().sort_values().unique()
    if days.isna().any() or len(dates) < 3:
        raise ValueError("Provide valid creation dates spanning at least three days.")

    validation_start = dates[int(len(dates) * 0.6)]
    test_start = dates[int(len(dates) * 0.8)]
    return (
        frame[days < validation_start],
        frame[(days >= validation_start) & (days < test_start)],
        frame[days >= test_start],
    )


def features(frame):
    excluded = ["transaction_id", "created_date", "actual_cost", "estimated_cost"]
    numeric = frame.drop(columns=LOCATIONS + excluded)
    return pd.concat([numeric.astype(float), frame[LOCATIONS].fillna("Unknown")], axis=1)


train, validation, test = split_by_date(data)
X_train, X_val, X_test = map(features, (train, validation, test))
y_train = train["actual_cost"].astype(float)
y_val = validation["actual_cost"].astype(float)
y_test = test["actual_cost"].astype(float)

# COMMAND ----------

# MAGIC %md ## Tune on validation RMSE

# COMMAND ----------

def build_model(params):
    encoder = ColumnTransformer(
        [("location", OneHotEncoder(handle_unknown="ignore"), LOCATIONS)],
        remainder="passthrough",
    )
    return make_pipeline(encoder, XGBRegressor(random_state=SEED, **params))


def rmse(actual, predicted):
    return mean_squared_error(actual, predicted) ** 0.5


def objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
    }
    model = build_model(params)
    model.fit(X_train, y_train)
    return rmse(y_val, model.predict(X_val))


study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=SEED))
study.optimize(objective, n_trials=50)

# COMMAND ----------

# MAGIC %md ## Refit and compare with existing estimates

# COMMAND ----------

def evaluate(model, X_test, y_test, estimates):
    predictions = model.predict(X_test)
    metrics = {
        "rmse_test": rmse(y_test, predictions),
        "mape_test": mean_absolute_percentage_error(y_test, predictions),
    }
    if len(y_test) > 1:
        metrics["r2_test"] = r2_score(y_test, predictions)

    # Compare both methods on exactly the orders that have an estimate.
    estimates = estimates.astype(float)
    available = estimates.notna()
    metrics["estimate_coverage"] = available.mean()
    if available.any():
        actual = y_test[available]
        metrics["baseline_rmse"] = rmse(actual, estimates[available])
        metrics["model_rmse_with_estimate"] = rmse(actual, predictions[available])
    return metrics


with mlflow.start_run(run_name="logistics_cost"):
    model = build_model(study.best_params)
    model.fit(pd.concat([X_train, X_val]), pd.concat([y_train, y_val]))
    metrics = evaluate(model, X_test, y_test, test["estimated_cost"])
    mlflow.log_params(study.best_params)
    mlflow.log_metrics({"rmse_validation": study.best_value, **metrics})
    model_info = mlflow.sklearn.log_model(
        model, artifact_path="model", input_example=X_train.head()
    )
    print(pd.Series(metrics).round(4))

# COMMAND ----------

# MAGIC %md ## Optional deployment to an existing endpoint

# COMMAND ----------

if DEPLOY:
    version = mlflow.register_model(model_info.model_uri, MODEL_NAME).version
    entity = {
        "entity_name": MODEL_NAME,
        "entity_version": version,
        "workload_size": "Small",
        "scale_to_zero_enabled": True,
    }
    get_deploy_client("databricks").update_endpoint(
        endpoint=ENDPOINT, config={"served_entities": [entity]}
    )
    mlflow.tracking.MlflowClient().set_registered_model_alias(
        MODEL_NAME, "Production", version
    )
    print(f"Requested deployment of {MODEL_NAME} version {version}")
