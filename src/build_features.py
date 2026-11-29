from pathlib import Path
import pandas as pd
from sklearn.metrics import roc_auc_score
from features import build_matrix

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "processed" / "phiusiil_clean.csv"

df = pd.read_csv(SRC)
y = df["phish"]

for kind in ("full", "host"):
    X = build_matrix(df["URL"], kind)
    out = X.copy()
    out["phish"] = y.values
    out["group"] = df["group"].values
    out.to_csv(ROOT / "data" / "processed" / f"features_{kind}.csv", index=False)
    print(kind, X.shape, "NaN:", int(X.isna().sum().sum()))
    auc = {}
    for c in X.columns:
        a = roc_auc_score(y, X[c])
        auc[c] = round(max(a, 1 - a), 4)
    print(pd.Series(auc).sort_values(ascending=False).to_string())