from pathlib import Path
from urllib.parse import urlsplit
import pandas as pd
import tldextract
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
PATH = ROOT / "data" / "raw" / "PhiUSIIL_Phishing_URL_Dataset.csv"

df = pd.read_csv(PATH, usecols=["URL", "label"])
df["phish"] = (df["label"] == 0).astype(int)


def parts(u):
    try:
        p = urlsplit(u)
        return p.scheme.lower(), (p.hostname or ""), p.path, p.query
    except ValueError:
        return "", "", "", ""


parsed = df["URL"].map(parts)
df["scheme"] = parsed.map(lambda t: t[0])
df["host"] = parsed.map(lambda t: t[1])
df["path"] = parsed.map(lambda t: t[2])
df["query"] = parsed.map(lambda t: t[3])

ext = tldextract.TLDExtract(include_psl_private_domains=True)
df["reg"] = df["host"].map(lambda h: ext(h).registered_domain or h)

df["is_https"] = (df["scheme"] == "https").astype(int)
df["has_www"] = df["host"].str.startswith("www.").astype(int)
df["has_path"] = (df["path"].str.strip("/") != "").astype(int)
df["has_query"] = (df["query"] != "").astype(int)
df["url_len"] = df["URL"].str.len()
df["n_dots"] = df["host"].str.count(r"\.")
df["digit_ratio"] = df["URL"].str.count(r"\d") / df["url_len"]

cols = ["is_https", "has_www", "has_path", "has_query", "url_len", "n_dots", "digit_ratio"]
print(df.groupby("phish")[cols].mean().round(4).T)

aucs = {}
for c in cols:
    a = roc_auc_score(df["phish"], df[c])
    aucs[c] = round(max(a, 1 - a), 4)
print(aucs)

for k, g in df.groupby("phish"):
    sizes = g["reg"].value_counts()
    print("phish" if k else "legit", "rows:", len(g), "groups:", len(sizes))
    print("largest:", sizes.head(8).to_dict())
    print("share of rows in groups >= 10:", round(sizes[sizes >= 10].sum() / len(g), 4))

common = set(df.loc[df["phish"] == 1, "reg"]) & set(df.loc[df["phish"] == 0, "reg"])
print("registered domains in both classes:", len(common))
print(sorted(common)[:20])

print(df.loc[(df["phish"] == 0) & (df["has_path"] == 1), "URL"].head(8).to_string())
print(df.loc[df["phish"] == 1, "URL"].sample(8, random_state=0).to_string())