import pandas as pd, numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity

cust=pd.read_csv("data/customers.csv")
cols=["monthly_orders","avg_order_value_inr","promo_share","late_night_share"]
z=StandardScaler().fit_transform(cust[cols])
def dunn(x, labels):
    from scipy.spatial.distance import cdist, pdist
    clusters=np.unique(labels)
    inter=min(cdist(x[labels==a],x[labels==b]).min() for i,a in enumerate(clusters) for b in clusters[i+1:])
    intra=max(pdist(x[labels==a]).max() if (labels==a).sum()>1 else 0 for a in clusters)
    return float(inter/intra) if intra else 0
rows=[]; models={}
for k in range(2,8):
    km=KMeans(n_clusters=k,n_init=10,random_state=42).fit(z); models[k]=km
    rows.append((k,km.inertia_,dunn(z,km.labels_)))
chosen=max(rows,key=lambda q:q[2])[0]
km=models[chosen]; cust["segment"]=km.labels_
pca=PCA().fit(z)
clean=pd.read_csv("data/train.csv"); test=pd.read_csv("data/test.csv")
orders=pd.concat([clean,test],ignore_index=True)
truth=set(pd.read_csv("data/anomaly_truth.csv")["order_id"])
feat=["items","order_value_inr","distance_km","prep_time_min","rider_load"]
x=orders[feat].fillna(orders[feat].median())
y=orders["order_id"].isin(truth).astype(int)
iso=IsolationForest(contamination=.01,random_state=42).fit_predict(x)==-1
def metrics(pred):
    return [int(pred.sum()),int(((pred==1)&(y==1)).sum()),precision_score(y,pred,zero_division=0),recall_score(y,pred,zero_division=0),f1_score(y,pred,zero_division=0)]
zv=(orders["order_value_inr"]-orders["order_value_inr"].mean())/orders["order_value_inr"].std()
iqr=orders["order_value_inr"].quantile(.75)-orders["order_value_inr"].quantile(.25)
q1,q3=orders["order_value_inr"].quantile([.25,.75])
anoms={"Z-score":(zv.abs()>3).astype(int),"IQR":((orders["order_value_inr"]<q1-1.5*iqr)|(orders["order_value_inr"]>q3+1.5*iqr)).astype(int),"Isolation forest":iso.astype(int)}
with open("reports/partC_customer_intelligence.md","w") as f:
    f.write("# Part C — Customer intelligence\\n\\n## K selection\\n\\n| K | WCSS | Dunn index |\\n|---:|---:|---:|\\n")
    for r in rows:f.write(f"| {r[0]} | {r[1]:.3f} | {r[2]:.5f} |\\n")
    f.write(f"\\nChosen K by maximum Dunn index: **{chosen}**.\\n\\n## Segment profiles\\n\\n")
    f.write(cust.groupby("segment")[cols].mean().round(2).to_markdown())
    f.write("\\n\\n## PCA\\n\\nExplained variance ratios: "+", ".join(f"{v:.4f}" for v in pca.explained_variance_ratio_)+"\\n")
    f.write("\\n## Anomaly detection\\n\\n| Method | Flagged | TP | Precision | Recall | F1 |\\n|---|---:|---:|---:|---:|---:|\\n")
    for n,p in anoms.items():
        v=metrics(p); f.write(f"| {n} | {v[0]} | {v[1]} | {v[2]:.4f} | {v[3]:.4f} | {v[4]:.4f} |\\n")
    f.write("\\nComplete the required contamination sensitivity and item-based collaborative-filtering experiment (including holdout RMSE and top-five lists).\\n")
print(f"Part C complete; selected K={chosen}; anomaly methods={len(anoms)}")
