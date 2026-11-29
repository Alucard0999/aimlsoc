from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"

runs = pd.read_csv(RES / "experiment_runs.csv")
cnt = runs.groupby("seed").size()
done = cnt[cnt == cnt.max()].index
runs = runs[runs["seed"].isin(done)].copy()
print("complete seeds:", sorted(int(s) for s in done), "rows per seed:", int(cnt.max()))

MODELS = ["LR", "DT", "RF"]
EVALS = ["phiusiil_grouped_test", "urlphish_all", "urlphish_no_domain_overlap"]
keys = ["eval", "features", "cv", "model"]


def ms(s, nd=4):
    s = pd.Series(s).astype(float)
    if s.isna().all():
        return "-"
    if len(s.dropna()) < 2:
        return f"{s.mean():.{nd}f}"
    return f"{s.mean():.{nd}f} ± {s.std(ddof=1):.{nd}f}"


main = runs.groupby(keys)[["precision", "recall", "f1", "pr_auc", "fpr"]].agg(ms).reset_index()
main = main.sort_values(keys)
main.to_csv(RES / "table_main.csv", index=False)
print("MAIN")
print(main.to_string(index=False))

c = runs[(runs["eval"] == EVALS[0]) & runs["model"].isin(MODELS)]
pc = c.pivot_table(index=["seed", "features", "model"], columns="cv", values="cv_f1").reset_index()
pc["gap"] = pc["random"] - pc["grouped"]
gap = pc.groupby(["features", "model"])["gap"].agg(
    mean_std=ms, random_higher_in=lambda s: int((s > 0).sum())
).reset_index()
gap["n_seeds"] = len(done)
gap.to_csv(RES / "table_cv_gap.csv", index=False)
print("CV F1 GAP (random CV minus grouped CV, same pool)")
print(gap.to_string(index=False))

rows = []
for e in EVALS:
    d = runs[(runs["eval"] == e) & runs["model"].isin(MODELS)]
    p = d.pivot_table(index=["seed", "features", "model"], columns="cv", values="f1").reset_index()
    p["diff"] = p["grouped"] - p["random"]
    for (f, m), g in p.groupby(["features", "model"]):
        rows.append({"eval": e, "features": f, "model": m,
                     "f1_grouped_minus_random": ms(g["diff"]),
                     "grouped_higher_in": int((g["diff"] > 0).sum()), "n_seeds": len(g)})
tuning = pd.DataFrame(rows)
tuning.to_csv(RES / "table_tuning_effect.csv", index=False)
print("TEST F1: grouped-CV tuning minus random-CV tuning")
print(tuning.to_string(index=False))

u = runs[runs["eval"] == "urlphish_all"].copy()
u["tpr"] = u["tp"] / (u["tp"] + u["fn"])
u["fpr_c"] = u["fp"] / (u["fp"] + u["tn"])
pis = {"prec_at_1pct": 0.01, "prec_at_5pct": 0.05, "prec_at_observed_14.55pct": 0.1455}
for k, v in pis.items():
    u[k] = v * u["tpr"] / (v * u["tpr"] + (1 - v) * u["fpr_c"])
prev = u.groupby(["features", "cv", "model"])[list(pis)].agg(ms).reset_index()
prev.to_csv(RES / "table_precision_at_prevalence.csv", index=False)
print("PRECISION AT PREVALENCE (URL-Phish TPR and FPR)")
print(prev.to_string(index=False))

cm = u.groupby(["features", "cv", "model"])[["tn", "fp", "fn", "tp"]].mean().round(1).reset_index()
cm.to_csv(RES / "table_confusion_urlphish.csv", index=False)
print("MEAN CONFUSION COUNTS ON URL-PHISH")
print(cm.to_string(index=False))