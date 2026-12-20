"""Run with streamlit run dashboard.py."""

import numpy as np
import pandas as pd
import streamlit as st

REQUIRED = ["created_date", "predicted_cost", "actual_cost"]
MIN_LABELS = 50
MIN_COVERAGE = 0.8


def example():
    rng = np.random.default_rng(42)
    dates = pd.date_range("2026-01-05", periods=84).repeat(20)
    n = len(dates)
    shifted = dates >= dates[-14 * 20]
    quantity = rng.poisson(12 + 6 * shifted, n)
    prediction = 40 + 3 * quantity
    return pd.DataFrame({
        "created_date": dates,
        "predicted_cost": prediction,
        "actual_cost": prediction + rng.normal(0, 5, n) + 10 * shifted,
        "total_quantity": quantity,
        "destination_country": rng.choice(["DE", "FR", "IT"], n),
    })


def prepare(df):
    if not set(REQUIRED) <= set(df) or len(df.columns) <= len(REQUIRED):
        raise ValueError("Include created_date, predicted_cost, actual_cost and at least one feature.")
    df = df.copy()
    dates = pd.to_datetime(df.pop("created_date")).dt.normalize()
    if dates.empty or dates.isna().any():
        raise ValueError("Every order needs a date.")
    for col in ["actual_cost", "predicted_cost"]:
        df[col] = pd.to_numeric(df[col])
        if not np.isfinite(df[col].dropna()).all():
            raise ValueError("Costs must be finite.")
    if df.predicted_cost.isna().any():
        raise ValueError("Every order needs a prediction.")
    df.index = dates
    return df.sort_index()


def performance(frame):
    error = frame.predicted_cost - frame.actual_cost
    return {
        "RMSE": np.sqrt(error.pow(2).mean()),
        "MAE": error.abs().mean(),
        "Labels": error.count(),
        "Coverage": error.count() / max(len(frame), 1),
    }


def drift(reference, recent):
    """Total variation distance between feature distributions."""
    scores = {}
    for name in reference.columns:
        if name in REQUIRED:
            continue
        a, b = reference[name], recent[name]
        if pd.api.types.is_numeric_dtype(a) and a.nunique() > 10:
            cuts = a.quantile([0.2, 0.4, 0.6, 0.8]).unique()
            edges = [-np.inf, *cuts, np.inf]
            a, b = pd.cut(a, edges), pd.cut(b, edges)
        left = a.astype("string").value_counts(normalize=True, dropna=False)
        right = b.astype("string").value_counts(normalize=True, dropna=False)
        scores[name] = left.sub(right, fill_value=0).abs().sum() / 2
    return pd.Series(scores, name="Distribution shift").sort_values(ascending=False)


def monitor(df, limit):
    start = df.index.min()
    day = pd.Timedelta(days=1)
    reference = df[df.index < start + 28 * day]
    baseline = performance(reference)
    weeks = pd.date_range(start + 28 * day, df.index.max() - 6 * day, freq="7D")
    if len(weeks) < 2:
        raise ValueError("Provide at least 42 days of orders.")
    history = pd.DataFrame([
        performance(df.loc[week:week + 6 * day]) for week in weeks
    ], index=weeks)
    recent = df.loc[weeks[-2]:weeks[-1] + 6 * day]
    threshold = baseline["RMSE"] * (1 + limit / 100)
    checks = pd.concat([pd.DataFrame([baseline]), history.tail(2)])
    if (checks.Labels < MIN_LABELS).any() or (checks.Coverage < MIN_COVERAGE).any():
        decision = "Insufficient actual costs"
    elif (history.RMSE.tail(2) > threshold).all():
        decision = "Retrain a candidate model"
    elif history.RMSE.iloc[-1] > threshold:
        decision = "Investigate the latest week"
    else:
        decision = "No retraining signal"
    shifts = drift(reference, recent) if min(len(reference), len(recent)) >= 50 else None
    return decision, baseline, threshold, history, shifts


st.set_page_config(page_title="Logistics costs", layout="wide")
st.title("Logistics cost monitor")
file = st.sidebar.file_uploader("Order history · CSV", type="csv")
limit = st.sidebar.slider("Allowed RMSE increase (%)", 5, 100, 20, 5)
demo = example()
st.sidebar.download_button("Download sample CSV", demo.to_csv(index=False), "orders.csv")
if file is None:
    st.caption("Synthetic demo · Upload a CSV to inspect your own model.")
try:
    data = prepare(pd.read_csv(file) if file else demo)
    decision, baseline, threshold, history, shifts = monitor(data, limit)
except (ValueError, TypeError, OverflowError) as exc:
    st.error(str(exc))
    st.stop()

end = history.index[-1] + pd.Timedelta(days=6)
st.subheader(decision)
if decision == "Insufficient actual costs":
    st.info("Check label coverage or wait for more completed orders before deciding.")
st.caption(f"Through {end:%d %b %Y} · Retrain after two consecutive weeks above "
           f"{threshold:.2f} RMSE. Require 50 actuals and 80% coverage in each week "
           "and the 28-day reference period.")
last = history.iloc[-1]
a, b, c, d = st.columns(4)
a.metric("Reference RMSE", f"{baseline['RMSE']:.2f}")
b.metric("Latest RMSE", f"{last.RMSE:.2f}")
c.metric("Latest MAE", f"{last.MAE:.2f}")
d.metric("Actual costs received", f"{last.Coverage:.0%}")
st.subheader("Weekly prediction error")
st.line_chart(history[["RMSE", "MAE"]].assign(Threshold=threshold))
with st.expander("Weekly results by start date"):
    st.dataframe(history)
st.subheader("Input drift")
st.caption("First 28 days vs latest 14 evaluated days. Zero means identical shares, "
           "one means no overlap. Investigate changes before retraining.")
if shifts is None:
    st.info("At least 50 orders per comparison period are needed for drift.")
else:
    if shifts.max() >= 0.2:
        st.warning("Review shifts of 0.20 or more, especially changes in missing values.")
    st.dataframe(shifts.to_frame(), column_config={
        shifts.name: st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.3f")
    })
