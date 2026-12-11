import pandas as pd
import numpy as np

def build_features(df, freq_counts=None):
    """Shared training/serving feature builder; do not learn counts from requests."""
    x = df.copy()
    if "order_ts" in x:
        ts = pd.to_datetime(x["order_ts"], errors="coerce")
        x["order_hour"] = ts.dt.hour
        x["order_dayofweek"] = ts.dt.dayofweek
    if "restaurant_id" in x and freq_counts is not None:
        x["restaurant_frequency"] = x["restaurant_id"].map(freq_counts).fillna(0)
    x = x.drop(columns=[c for c in
        ["order_id","customer_id","order_ts","delivery_time_min","cancelled","refund_issued"]
        if c in x], errors="ignore")
    for c in ["city","weather","payment_mode"]:
        if c in x:
            x[c] = x[c].astype("object").fillna("missing")
    return x
