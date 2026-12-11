from pathlib import Path
import pandas as pd
from mlops.pipeline_gates import run_gates
ok, reasons = run_gates()
print("Release gates:", "PASS" if ok else "FAIL")
for r in reasons: print("-",r)
if not ok: raise SystemExit(1)
