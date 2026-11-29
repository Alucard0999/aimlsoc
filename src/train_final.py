from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RES = ROOT / "results"
MODELS.mkdir(exist_ok=True)
SEED = 0

d = pd.read_csv(PROC / "features_host.csv")
y = d["phish"].to_numpy()
groups = d["group"].to_numpy()
cols = [c for c in d.columns if c not in ("phish", "group")]
X = d[cols].to_numpy(dtype=float)

cv = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y, groups))
gs = GridSearchCV(
    RandomForestClassifier(n_jobs=-1, random_state=SEED),
    {"n_estimators": [100, 200], "max_depth": [10, None]},
    scoring="f1",
    cv=cv,
    refit=True,
)
gs.fit(X, y)
print("best params:", gs.best_params_)
print("grouped CV F1:", round(gs.best_score_, 4))

joblib.dump({"model": gs.best_estimator_, "features": cols}, MODELS / "host_rf.joblib")

imp = pd.Series(gs.best_estimator_.feature_importances_, index=cols).sort_values(ascending=False)
print(imp.round(4).to_string())
imp.to_csv(RES / "host_rf_importance.csv", header=["importance"])
print("saved:", MODELS / "host_rf.joblib")