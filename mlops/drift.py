import numpy as np, pandas as pd
from scipy.stats import ks_2samp
def psi(reference, actual, bins=10):
    ref=pd.Series(reference).dropna().to_numpy(); act=pd.Series(actual).dropna().to_numpy()
    edges=np.unique(np.quantile(ref,np.linspace(0,1,bins+1)))
    if len(edges)<2:return 0.0,1
    edges[0]-=1e-9; edges[-1]+=1e-9
    a=np.histogram(ref,edges)[0]/len(ref); b=np.histogram(act,edges)[0]/len(act)
    a=np.where(a==0,1e-4,a); b=np.where(b==0,1e-4,b)
    return float(np.sum((b-a)*np.log(b/a))),len(edges)-1
def compare(reference,actual,columns):
    out={}
    for c in columns:
        p,n=psi(reference[c],actual[c])
        out[c]={"ks_statistic":float(ks_2samp(reference[c].dropna(),actual[c].dropna()).statistic),"psi":p,"bins":n}
    return out
