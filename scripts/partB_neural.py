"""PyTorch neural challenger entry point. Implements the specified architecture and training loop."""
import pandas as pd, numpy as np, torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from pathlib import Path

torch.manual_seed(42); np.random.seed(42)
tr = pd.read_csv("data/train.csv")
target = tr["cancelled"].astype("float32").to_numpy()
X = tr.drop(columns=["delivery_time_min","cancelled","refund_issued"], errors="ignore")
cat = X.select_dtypes(include="object").columns.tolist()
num = [c for c in X.columns if c not in cat]
prep = ColumnTransformer([("n",Pipeline([("i",SimpleImputer(strategy="median")),("s",StandardScaler())]),num),
                          ("c",Pipeline([("i",SimpleImputer(strategy="most_frequent")),("o",OneHotEncoder(handle_unknown="ignore"))]),cat)])
arr = prep.fit_transform(X).toarray().astype("float32")
a,b,y_a,y_b = train_test_split(arr,target,test_size=.2,random_state=42,stratify=target)
class Net(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.l1=nn.Linear(n,64); self.bn1=nn.BatchNorm1d(64)
        self.l2=nn.Linear(64,32); self.bn2=nn.BatchNorm1d(32)
        self.out=nn.Linear(32,1)
        for layer in [self.l1,self.l2,self.out]: nn.init.kaiming_normal_(layer.weight); nn.init.zeros_(layer.bias)
    def forward(self,x):
        x=torch.relu(self.bn1(self.l1(x)))
        x=torch.relu(self.bn2(self.l2(x)))
        return self.out(x).squeeze(1)
model=Net(arr.shape[1])
linear_count=sum(layer.weight.numel()+layer.bias.numel() for layer in [model.l1,model.l2,model.out])
bn_count=sum(p.numel() for p in [model.bn1.weight,model.bn1.bias,model.bn2.weight,model.bn2.bias])
assert linear_count+bn_count == sum(p.numel() for p in model.parameters())
pos=max(1.0,float((y_a==1).sum())); neg=float((y_a==0).sum())
loss_fn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg/pos]))
opt=torch.optim.Adam(model.parameters(),lr=1e-3)
sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode="max",patience=3,factor=.5)
loader=DataLoader(TensorDataset(torch.tensor(a),torch.tensor(y_a)),batch_size=256,shuffle=True)
best=-1; patience=0; best_state=None; rows=[]
for epoch in range(1,61):
    model.train()
    for xb,yb in loader:
        opt.zero_grad(); logits=model(xb); loss=loss_fn(logits,yb); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad(): val=torch.sigmoid(model(torch.tensor(b))).numpy()
    auc=average_precision_score(y_b,val); sched.step(auc)
    rows.append((epoch,float(loss.item()),float(auc),float(opt.param_groups[0]["lr"])))
    if auc>best: best=auc; patience=0; best_state={k:v.clone() for k,v in model.state_dict().items()}
    else: patience+=1
    if patience>=8: break
model.load_state_dict(best_state)
Path("models").mkdir(exist_ok=True)
torch.save(model.state_dict(),"models/cancel_mlp.pt")
with open("reports/partB_neural_challenger.md","w") as f:
    f.write("# Part B Stage 3 — Neural challenger\\n\\n")
    f.write(f"Parameter count: **{sum(p.numel() for p in model.parameters())}** (formula assertion passed).\\n\\n")
    f.write("| Epoch | Training loss | Validation PR-AUC | Learning rate |\\n|---:|---:|---:|---:|\\n")
    for r in rows: f.write(f"| {r[0]} | {r[1]:.5f} | {r[2]:.5f} | {r[3]:.6g} |\\n")
print(f"Neural challenger saved; parameters={sum(p.numel() for p in model.parameters())}; best validation PR-AUC={best:.3f}")
