import numpy as np
from sklearn.metrics import mean_squared_error, average_precision_score

def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

def pr_auc(y_true, probability):
    return float(average_precision_score(y_true, probability))
