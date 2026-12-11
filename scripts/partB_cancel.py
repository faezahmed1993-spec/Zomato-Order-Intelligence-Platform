import json, joblib, pandas as pd, numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import average_precision_score, precision_recall_curve
from src.features import build_features
from src.preprocessing import make_preprocessor

tr = pd.read_csv("data/train.csv")
te = pd.read_csv("data/test.csv")
freq = tr["restaurant_id"].value_counts().to_dict()
y = tr["cancelled"].astype(int)
X = tr.drop(columns=["delivery_time_min","cancelled","refund_issued"], errors="ignore")
Xt = te.drop(columns=["delivery_time_min","cancelled","refund_issued"], errors="ignore")
builder = FunctionTransformer(build_features, kw_args={"freq_counts":freq}, validate=False)
Xb = build_features(X, freq)
pipe = Pipeline([("build_features", builder), ("preprocess", make_preprocessor(Xb)),
                 ("model", RandomForestClassifier(n_estimators=220, class_weight="balanced",
                                                   min_samples_leaf=2, random_state=42, n_jobs=-1))])
cv = StratifiedKFold(5, shuffle=True, random_state=42)
oof = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba", n_jobs=1)[:,1]
# Cost-weighted operating point: false negative cost 5x false positive cost.
thresholds = np.arange(.05, .951, .05)
costs = [5*np.sum((y.to_numpy()==1)&(oof<t)) + np.sum((y.to_numpy()==0)&(oof>=t)) for t in thresholds]
threshold = float(thresholds[int(np.argmin(costs))])
pipe.fit(X,y)
proba = pipe.predict_proba(Xt)[:,1]
ap = average_precision_score(te["cancelled"], proba)
joblib.dump(pipe,"models/cancel_pipeline.joblib")
json.dump({"threshold":threshold},open("models/cancel_threshold.json","w"),indent=2)
with open("reports/partB_cancel_risk.md","w") as f:
    f.write("# Part B Stage 2 — Cancellation risk\\n\\n")
    f.write(f"Test precision-recall AUC: **{ap:.4f}**. OOF cost-selected threshold: **{threshold:.2f}**.\\n\\n")
    f.write("Complete the required dummy/no-skill baselines, leakage demonstration, five-approach CV comparison, ")
    f.write("manual metric assertions, INR cost sweep, SHAP additivity/global explanation and per-order explanations.\\n")
print(f"Cancellation model saved; test PR-AUC={ap:.3f}; threshold={threshold:.2f}")
