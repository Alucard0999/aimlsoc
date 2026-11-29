from pathlib import Path
from urllib.parse import urlsplit
import pandas as pd
import tldextract

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
EXT = tldextract.TLDExtract(include_psl_private_domains=True)


def pick(cols, words):
    for c in cols:
        if any(w in c.lower() for w in words):
            return c
    return None


def safe(x):
    try:
        return urlsplit(x)
    except ValueError:
        return urlsplit("")


for name in ("legitphish", "urlphish"):
    files = sorted((RAW / name).rglob("*.csv"))
    print("=====", name, [str(f.relative_to(RAW)) for f in files])
    if not files:
        continue
    df = pd.read_csv(files[0])
    print(df.shape)
    print(df.columns.tolist())
    u = pick(df.columns, ("url",))
    lab = pick(df.columns, ("label", "class", "status", "type"))
    print("url column:", u, "| label column:", lab)
    if lab:
        print(df[lab].value_counts().to_string())
    if not u:
        continue
    s = df[u].astype(str).str.strip()
    p = s.map(safe)
    feat = pd.DataFrame({
        "has_scheme": s.str.contains("://"),
        "https": s.str.lower().str.startswith("https"),
        "www": p.map(lambda q: (q.hostname or "").startswith("www.")),
        "has_path": p.map(lambda q: q.path.strip("/") != ""),
        "has_query": p.map(lambda q: q.query != ""),
        "ends_slash": s.str.endswith("/"),
        "len": s.str.len(),
    })
    key = df[lab] if lab else pd.Series(0, index=df.index)
    print(feat.groupby(key).mean().round(4).T.to_string())
    print("duplicate URLs:", int(s.duplicated().sum()))
    reg = p.map(lambda q: EXT(q.hostname or "").top_domain_under_public_suffix or (q.hostname or ""))
    for k, g in reg.groupby(key):
        vc = g.value_counts()
        print(k, "domain groups:", len(vc), "top:", vc.head(5).to_dict())
    for k, g in s.groupby(key):
        print(k, g.sample(min(5, len(g)), random_state=0).tolist())