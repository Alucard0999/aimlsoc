from pathlib import Path
from urllib.parse import urlsplit
import pandas as pd
import tldextract
from sklearn.metrics import confusion_matrix
from features import normalize_url

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "urlphish" / "Dataset.csv"
BASE = ROOT / "data" / "processed" / "phiusiil_clean.csv"
OUT = ROOT / "data" / "processed" / "urlphish_clean.csv"
EXT = tldextract.TLDExtract(include_psl_private_domains=True)

df = pd.read_csv(RAW, usecols=["url", "label"]).rename(columns={"url": "URL", "label": "phish"})
print("raw rows:", len(df))

df["URL"] = df["URL"].map(lambda u: normalize_url(u, assume_scheme="http"))
print("unparsable removed:", int(df["URL"].isna().sum()))
df = df.dropna(subset=["URL"])

nun = df.groupby("URL")["phish"].nunique()
conflict = nun[nun > 1].index
print("conflicting-label rows removed:", int(df["URL"].isin(conflict).sum()))
df = df[~df["URL"].isin(conflict)]

n_before = len(df)
df = df.drop_duplicates(subset="URL").reset_index(drop=True)
print("duplicates removed:", n_before - len(df))

host = df["URL"].map(lambda u: urlsplit(u).hostname or "")
df["group"] = host.map(lambda h: EXT(h).top_domain_under_public_suffix or h)

base = pd.read_csv(BASE)
url_overlap = df["URL"].isin(set(base["URL"]))
print("exact URL overlap with PhiUSIIL by class:")
print(pd.crosstab(df["phish"], url_overlap))
df = df[~url_overlap].reset_index(drop=True)

df["dom_overlap"] = df["group"].isin(set(base["group"]))
print("rows sharing a registered domain with PhiUSIIL, by class:")
print(df.groupby("phish")["dom_overlap"].agg(["sum", "mean"]).round(4))

print("final rows:", len(df))
print(df["phish"].value_counts())
print(df["phish"].value_counts(normalize=True).round(4))
print(df.groupby("phish")["group"].nunique())

parts = df["URL"].map(urlsplit)
is_https = parts.map(lambda p: p.scheme) == "https"
has_www = parts.map(lambda p: (p.hostname or "").startswith("www."))
bare = parts.map(lambda p: p.path == "" and p.query == "")
pred = (~(is_https & has_www & bare)).astype(int)
y = df["phish"]
tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
print("rule on URL-Phish:")
print("precision:", round(tp / (tp + fp), 4))
print("recall:", round(tp / (tp + fn), 4))
print("f1:", round(2 * tp / (2 * tp + fp + fn), 4))
print("fpr:", round(fp / (fp + tn), 4))

df[["URL", "phish", "group", "dom_overlap"]].to_csv(OUT, index=False)
print("saved:", OUT)