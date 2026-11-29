import sys
import time
from pathlib import Path
from urllib.parse import urlsplit
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from features import build_matrix

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)
N_SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 1
SEEDS = list(range(N_SEEDS))


def rule_pred(urls):
    parts = urls.map(urlsplit)
    https = parts.map(lambda p: p.scheme) == "https"
    www = parts.map(lambda p: (p.hostname or "").startswith("www."))
    bare = parts.map(lambda p: p.path == "" and p.query == "")
    return (~(https & www & bare)).astype(int).to_numpy()


def metrics(y_true, pred, score=None):
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {
        "precision": p,
        "recall": r,
        "f1": f,
        "pr_auc": average_precision_score(y_true, score) if score is not None else np.nan,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def spec(name, seed):
    if name == "LR":
        est = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed))
        return est, {"logisticregression__C": [0.01, 0.1, 1, 10, 100]}, -1
    if name == "DT":
        return DecisionTreeClassifier(random_state=seed), {"max_depth": [5, 10, 20, None]}, -1
    est = RandomForestClassifier(n_jobs=-1, random_state=seed)
    return est, {"n_estimators": [100, 200], "max_depth": [10, None]}, 1


base = pd.read_csv(PROC / "phiusiil_clean.csv")
ext = pd.read_csv(PROC / "urlphish_clean.csv")
y = base["phish"].to_numpy()
groups = base["group"].to_numpy()
ey = ext["phish"].to_numpy()
ext_mask = ~ext["dom_overlap"].to_numpy(dtype=bool)

X = {}
EX = {}
for kind in ("full", "host"):
    X[kind] = pd.read_csv(PROC / f"features_{kind}.csv").drop(columns=["phish", "group"]).to_numpy(dtype=float)
    EX[kind] = build_matrix(ext["URL"], kind).to_numpy(dtype=float)

rule_base = rule_pred(base["URL"])
rule_ext = rule_pred(ext["URL"])

rows = []
for seed in SEEDS:
    t_seed = time.time()
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    pool, test = next(sgkf.split(np.zeros(len(y)), y, groups))
    yp, gp = y[pool], groups[pool]
    folds = {
        "random": list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros(len(yp)), yp)),
        "grouped": list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros(len(yp)), yp, gp)),
    }
    print("seed", seed, "pool", len(pool), "test", len(test), "shared groups", len(set(gp) & set(groups[test])))

    rule_sets = {
        "phiusiil_grouped_test": (y[test], rule_base[test]),
        "urlphish_all": (ey, rule_ext),
        "urlphish_no_domain_overlap": (ey[ext_mask], rule_ext[ext_mask]),
    }
    for e, (yt, pr) in rule_sets.items():
        rows.append({"seed": seed, "eval": e, "features": "-", "cv": "-", "model": "RULE",
                     **metrics(yt, pr), "cv_f1": np.nan, "best_params": ""})

    for kind in ("full", "host"):
        Xp = X[kind][pool]
        eval_sets = {
            "phiusiil_grouped_test": (X[kind][test], y[test]),
            "urlphish_all": (EX[kind], ey),
            "urlphish_no_domain_overlap": (EX[kind][ext_mask], ey[ext_mask]),
        }
        for cv_name, fl in folds.items():
            for model_name in ("LR", "DT", "RF"):
                t0 = time.time()
                est, grid, jobs = spec(model_name, seed)
                gs = GridSearchCV(est, grid, scoring="f1", cv=fl, n_jobs=jobs, refit=True)
                gs.fit(Xp, yp)
                for e, (Xe, ye) in eval_sets.items():
                    score = gs.predict_proba(Xe)[:, 1]
                    pred = (score >= 0.5).astype(int)
                    rows.append({"seed": seed, "eval": e, "features": kind, "cv": cv_name, "model": model_name,
                                 **metrics(ye, pred, score), "cv_f1": gs.best_score_,
                                 "best_params": str(gs.best_params_)})
                print(seed, kind, cv_name, model_name, gs.best_params_, "cv_f1", round(gs.best_score_, 4),
                      "time", round(time.time() - t0, 1))
    pd.DataFrame(rows).to_csv(RES / "experiment_runs.csv", index=False)
    print("seed", seed, "done in", round(time.time() - t_seed, 1), "s")

res = pd.DataFrame(rows)
keys = ["eval", "features", "cv", "model"]
cols = ["precision", "recall", "f1", "pr_auc", "fpr", "cv_f1"]
agg = res.groupby(keys)[cols].agg(["mean", "std"])
agg.columns = [f"{a}_{b}" for a, b in agg.columns]
agg = agg.round(4).reset_index()
agg.to_csv(RES / "experiment_summary.csv", index=False)
show = keys + ["f1_mean", "f1_std", "precision_mean", "recall_mean", "pr_auc_mean", "fpr_mean", "cv_f1_mean"]
print(agg[show].to_string(index=False))