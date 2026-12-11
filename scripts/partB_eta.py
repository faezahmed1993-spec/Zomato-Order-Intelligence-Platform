import json, joblib, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.ensemble import RandomForestRegressor
from src.features import build_features
from src.preprocessing import make_preprocessor
from src.evaluation import rmse

tr = pd.read_csv("data/train.csv")
te = pd.read_csv("data/test.csv")
freq = tr["restaurant_id"].value_counts().to_dict()
y = tr["delivery_time_min"]
X = tr.drop(columns=["delivery_time_min","cancelled","refund_issued"], errors="ignore")
Xt = te.drop(columns=["delivery_time_min","cancelled","refund_issued"], errors="ignore")
builder = FunctionTransformer(build_features, kw_args={"freq_counts":freq}, validate=False)
Xb = build_features(X, freq)
pipe = Pipeline([("build_features", builder), ("preprocess", make_preprocessor(Xb)),
                 ("model", RandomForestRegressor(n_estimators=180, min_samples_leaf=2,
                                                  random_state=42, n_jobs=-1))])
pipe.fit(X, y)
pred = pipe.predict(Xt)
score = rmse(te["delivery_time_min"], pred)
joblib.dump(pipe, "models/eta_pipeline.joblib")
with open("reports/partB_eta_model.md","w") as f:
    f.write(f"# Part B Stage 1 — ETA regression\\n\\nTest RMSE: **{score:.4f} minutes**.\\n\\n")
    f.write("Model: RandomForestRegressor; the saved pipeline starts with the shared build_features transformer. ")
    f.write("Add baseline comparison, leakage register, CV results, residual diagnostics and feature interpretation after the full run.\\n")
print(f"ETA model saved; test RMSE={score:.3f} minutes")
