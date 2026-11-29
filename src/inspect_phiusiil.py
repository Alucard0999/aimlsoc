from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PATH = ROOT / "data" / "raw" / "PhiUSIIL_Phishing_URL_Dataset.csv"

df = pd.read_csv(PATH)
LABEL = "label" if "label" in df.columns else df.columns[-1]

print(df.shape)
print(df.columns.tolist())
print(df[LABEL].value_counts())
print(df[LABEL].value_counts(normalize=True).round(4))
print(df[["URL", "Domain", "TLD", LABEL]].head(10).to_string())
print("duplicate URLs:", df["URL"].duplicated().sum())
print("URLs in both classes:", (df.groupby("URL")[LABEL].nunique() > 1).sum())
print("nulls:", df[["URL", LABEL]].isna().sum().to_dict())
print(df.groupby(LABEL)["URL"].apply(lambda s: s.str.lower().str.startswith("https").mean()))
print(df.groupby(LABEL)["URL"].apply(lambda s: s.str.count("/").median()))
print(df.groupby(LABEL)["Domain"].nunique())
for k, g in df.groupby(LABEL):
    print(k, g["Domain"].value_counts().head(10).to_dict())