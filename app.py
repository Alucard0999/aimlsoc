import sys
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from features import extract_features_host, normalize_url

st.set_page_config(page_title="Phishing URL detector", layout="centered")


@st.cache_resource
def load_model():
    bundle = joblib.load(ROOT / "models" / "host_rf.joblib")
    return bundle["model"], bundle["features"]


@st.cache_data
def load_importance():
    return pd.read_csv(ROOT / "results" / "host_rf_importance.csv", index_col=0)["importance"]


model, features = load_model()


def score_urls(urls):
    rows, index = [], []
    for i, u in enumerate(urls):
        n = normalize_url(u, assume_scheme="http")
        if n is None:
            continue
        try:
            rows.append(extract_features_host(n))
            index.append(i)
        except Exception:
            continue
    scores = pd.Series(index=range(len(urls)), dtype=float)
    if rows:
        X = pd.DataFrame(rows)[features].to_numpy(dtype=float)
        scores.loc[index] = model.predict_proba(X)[:, 1]
    return scores, pd.DataFrame(rows, index=index)


st.title("Phishing URL detector")
st.caption("Random Forest on hostname features only. The URL is never opened or visited.")

threshold = st.sidebar.slider("Decision threshold", 0.05, 0.95, 0.50, 0.05)
st.sidebar.markdown(
    "**Limitations.** The model looks only at the hostname, not at the path, "
    "page content or reputation. On an external test set (URL-Phish) at threshold 0.5 "
    "it missed about 29% of phishing URLs and flagged about 8% of safe ones. "
    "The score is a model output, not a calibrated probability. "
    "This is a research prototype, not a security product."
)

tab1, tab2 = st.tabs(["Single URL", "Batch (CSV)"])

with tab1:
    url = st.text_input("URL")
    if st.button("Check") and url.strip():
        scores, feats = score_urls([url])
        if scores.isna().iloc[0]:
            st.error("Could not parse this URL.")
        else:
            s = float(scores.iloc[0])
            if s >= threshold:
                st.error(f"Potentially phishing, score {s:.2f}")
            else:
                st.success(f"Looks legitimate, score {s:.2f}")
            st.progress(min(max(s, 0.0), 1.0))
            st.dataframe(feats.T.rename(columns={0: "value"}))

with tab2:
    up = st.file_uploader("CSV file with a 'url' column", type="csv")
    if up is not None:
        df = pd.read_csv(up)
        if "url" not in df.columns:
            st.error("Column 'url' not found.")
        else:
            scores, _ = score_urls(df["url"].astype(str).tolist())
            out = df.copy()
            out["score"] = scores.round(4).to_numpy()
            out["verdict"] = [
                "invalid" if pd.isna(s) else ("phishing" if s >= threshold else "legitimate")
                for s in out["score"]
            ]
            st.dataframe(out)
            st.write(out["verdict"].value_counts())
            st.download_button(
                "Download results (CSV)",
                out.to_csv(index=False).encode("utf-8"),
                "results.csv",
                "text/csv",
            )

with st.expander("What the model looks at"):
    st.bar_chart(load_importance())