from pathlib import Path
from urllib.parse import urlsplit
import pandas as pd
import tldextract
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "PhiUSIIL_Phishing_URL_Dataset.csv"
OUT = ROOT / "data" / "processed" / "phiusiil_clean.csv"
OUT.parent.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RAW, usecols=["URL", "label"])
df["phish"] = (df["label"] == 0).astype(int)
df = df.drop(columns="label")
df["URL"] = df["URL"].astype(str).str.strip()
n_raw = len(df)

print("raw rows:", n_raw)
print("raw URLs ending with '/':")
print(df.groupby("phish")["URL"].apply(lambda s: s.str.endswith("/").mean()).round(4))


def normalize(u):
    try:
        p = urlsplit(u)
        if not p.scheme or not p.netloc:
            return None
        return p._replace(scheme=p.scheme.lower(), netloc=p.netloc.lower(), path=p.path.rstrip("/")).geturl()
    except ValueError:
        return None


df["URL"] = df["URL"].map(normalize)
n_bad = int(df["URL"].isna().sum())
df = df.dropna(subset=["URL"])

nun = df.groupby("URL")["phish"].nunique()
conflict = nun[nun > 1].index
n_conflict = int(df["URL"].isin(conflict).sum())
df = df[~df["URL"].isin(conflict)]

n_before = len(df)
df = df.drop_duplicates(subset="URL").reset_index(drop=True)
n_dup = n_before - len(df)

ext = tldextract.TLDExtract(include_psl_private_domains=True)
host = df["URL"].map(lambda u: urlsplit(u).hostname or "")
df["group"] = host.map(lambda h: ext(h).top_domain_under_public_suffix or h)

print("unparsable removed:", n_bad)
print("conflicting-label rows removed:", n_conflict)
print("duplicates removed:", n_dup)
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

print("rule baseline")
print("accuracy:", round(accuracy_score(y, pred), 4))
print("precision:", round(precision_score(y, pred), 4))
print("recall:", round(recall_score(y, pred), 4))
print("f1:", round(f1_score(y, pred), 4))

df[["URL", "phish", "group"]].to_csv(OUT, index=False)
print("saved:", OUT)