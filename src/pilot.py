from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
SEED = 42


def make_models():
    return {
        "LR": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED)),
        "DT": DecisionTreeClassifier(random_state=SEED),
        "RF": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED),
    }


def split_random(y, groups):
    idx = np.arange(len(y))
    return train_test_split(idx, test_size=0.2, stratify=y, random_state=SEED)


def split_grouped(y, groups):
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    return next(sgkf.split(np.zeros(len(y)), y, groups))


def metrics(y_true, proba):
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        "precision": precision_score(y_true, pred),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "pr_auc": average_precision_score(y_true, proba),
        "fpr": fp / (fp + tn),
    }


rows = []
for kind in ("full", "host"):
    d = pd.read_csv(PROC / f"features_{kind}.csv")
    y = d["phish"].to_numpy()
    groups = d["group"].to_numpy()
    X = d.drop(columns=["phish", "group"]).to_numpy(dtype=float)
    for split_name, fn in (("random", split_random), ("grouped", split_grouped)):
        tr, te = fn(y, groups)
        shared = len(set(groups[tr]) & set(groups[te]))
        in_train = float(np.isin(groups[te], groups[tr]).mean())
        print(kind, split_name, "train", len(tr), "test", len(te),
              "shared groups", shared,
              "test rows with group in train", round(in_train, 4),
              "test phish share", round(float(y[te].mean()), 4))
        for name, model in make_models().items():
            model.fit(X[tr], y[tr])
            proba = model.predict_proba(X[te])[:, 1]
            rows.append({"features": kind, "split": split_name, "model": name, **metrics(y[te], proba)})

res = pd.DataFrame(rows).round(4)
print(res.to_string(index=False))
res.to_csv(ROOT / "results" / "pilot_single_seed.csv", index=False)