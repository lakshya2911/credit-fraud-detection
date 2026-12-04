"""
Fraud Guard - Risk Intelligence Platform (Streamlit version).
Run locally:  streamlit run fraud_app_streamlit.py

Deployment: commit fraud_model.joblib (created by the desktop app or by this
app on first run) next to this file, plus requirements.txt.
"""
import random
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
MODEL_PATH = HERE / "fraud_model.joblib"
CSV_CANDIDATES = [HERE / "creditcardFraud.csv", HERE / "data" / "creditcardFraud.csv"]
TARGET = "class"
VISIBLE_INPUTS = ("Time", "Amount")
LABELS = {"Time": "Time (s)", "Amount": "Amount (EUR)"}

st.set_page_config(page_title="Fraud Guard | Risk Intelligence", layout="wide")

NAVY, ACCENT = "#0a2540", "#1b4fd8"
st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stApp {{ font-family: 'Inter', 'Segoe UI', Arial, sans-serif; }}
.stApp {{ background: #f1f4f9; }}
section[data-testid="stSidebar"] {{ background: {NAVY}; }}
section[data-testid="stSidebar"] * {{ color: #dbe4f0 !important; }}
h1 {{ color: #0f1b2d; font-weight: 700; margin-bottom: 0; }}
.sub {{ color: #5f6f86; margin-bottom: 18px; }}
.bar {{ height: 3px; width: 44px; background: {ACCENT}; margin: 6px 0 22px; }}
.card {{ background: #fff; border: 1px solid #dde3ec; border-radius: 10px; padding: 16px 20px; }}
.k {{ font-size: 11px; font-weight: 700; letter-spacing: .06em; color: #5f6f86; text-transform: uppercase; }}
.v {{ font-size: 28px; font-weight: 700; color: #0f1b2d; }}
.s {{ font-size: 12px; color: #5f6f86; }}
.res {{ border-radius: 10px; padding: 20px 24px; border: 1px solid; }}
.res h2 {{ margin: 0; font-size: 22px; }}
.good {{ background: #ecfdf3; border-color: #9fdcb8; color: #15803d; }}
.bad {{ background: #fef2f2; border-color: #f2b3b3; color: #b91c1c; }}
.idle {{ background: #fff; border-color: #dde3ec; color: #0f1b2d; }}
div.stButton > button {{ background: {ACCENT}; color: #fff; border: 0; border-radius: 6px; font-weight: 600; }}
div.stButton > button:hover {{ background: #153fb0; color: #fff; }}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------- model logic ----------------
def encode_target(y):
    if pd.api.types.is_numeric_dtype(y):
        return y.astype(int)
    mapping = {"yes": 1, "no": 0, "y": 1, "n": 0, "true": 1, "false": 0,
               "fraud": 1, "legit": 0, "1": 1, "0": 0}
    out = y.astype(str).str.strip().str.lower().map(mapping)
    if out.isna().any():
        raise ValueError(f"Unrecognised labels in '{TARGET}'")
    return out.astype(int)


def train_and_save(csv_path):
    df = pd.read_csv(csv_path)
    X = df.drop(TARGET, axis=1)
    y = encode_target(df[TARGET])
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    model = LogisticRegression(class_weight="balanced", max_iter=1000)
    model.fit(scaler.fit_transform(X_tr), y_tr)
    Xs = scaler.transform(X_te)
    pred, proba = model.predict(Xs), model.predict_proba(Xs)[:, 1]
    bundle = {
        "model": model, "scaler": scaler, "features": list(X.columns),
        "medians": X.median(),
        "samples": {"legit": X_te[y_te == 0].head(25).to_dict("records"),
                    "fraud": X_te[y_te == 1].head(25).to_dict("records")},
        "metrics": {
            "report": pd.DataFrame(classification_report(y_te, pred, output_dict=True)).T,
            "cm": confusion_matrix(y_te, pred),
            "roc_auc": roc_auc_score(y_te, proba),
            "pr_auc": average_precision_score(y_te, proba),
        },
    }
    joblib.dump(bundle, MODEL_PATH)
    return bundle


@st.cache_resource(show_spinner="Loading fraud model...")
def load_art():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    for p in CSV_CANDIDATES:
        if p.exists():
            return train_and_save(p)
    return None


def predict(art, frame):
    scaled = art["scaler"].transform(frame[art["features"]].values)
    return art["model"].predict_proba(scaled)[:, 1]


def stat(title, value, sub="", color="#0f1b2d"):
    return (f'<div class="card"><div class="k">{title}</div>'
            f'<div class="v" style="color:{color}">{value}</div>'
            f'<div class="s">{sub}</div></div>')


def header(title, sub):
    st.markdown(f"<h1>{title}</h1><div class='sub'>{sub}</div><div class='bar'></div>",
                unsafe_allow_html=True)


art = load_art()
if art is None:
    st.error("No fraud_model.joblib or creditcardFraud.csv found next to this file.")
    st.stop()

features = art["features"]
visible = [f for f in VISIBLE_INPUTS if f in features] or [
    f for f in features if not (f.startswith("V") and f[1:].isdigit())]
hidden = [f for f in features if f not in visible]

# ---------------- state ----------------
ss = st.session_state
if "hidden_vals" not in ss:
    ss.hidden_vals = {f: float(art["medians"][f]) for f in hidden}
    ss.ctx = "baseline (average) values"
    ss.p = None
    for f in visible:
        ss[f"in_{f}"] = float(art["medians"][f])


def load_sample(kind):
    pool = art.get("samples", {}).get(kind, [])
    if not pool:
        return
    row = random.choice(pool)
    ss.hidden_vals = {f: float(row[f]) for f in hidden}
    for f in visible:
        ss[f"in_{f}"] = float(row[f])
    ss.ctx = f"real {'legitimate' if kind == 'legit' else 'fraudulent'} sample loaded"
    ss.p = None


def reset():
    ss.hidden_vals = {f: float(art["medians"][f]) for f in hidden}
    for f in visible:
        ss[f"in_{f}"] = float(art["medians"][f])
    ss.ctx = "baseline (average) values"
    ss.p = None


# ---------------- sidebar ----------------
with st.sidebar:
    st.markdown("## Fraud Guard")
    st.caption("Risk Intelligence")
    page = st.radio("WORKSPACE", ["Single Transaction", "Batch Screening",
                                  "Model Performance"])
    st.markdown("---")
    threshold = st.slider("Alert threshold", 0.05, 0.95, 0.50, 0.05, format="%.2f")
    st.caption("Lower: catches more fraud\n\nHigher: fewer false alarms")

# ---------------- pages ----------------
if page == "Single Transaction":
    header("Single Transaction", "Assess the fraud risk of an individual payment.")
    cols = st.columns(len(visible))
    for c, f in zip(cols, visible):
        c.number_input(LABELS.get(f, f), key=f"in_{f}", format="%.4f")
    st.caption(f"Additional card attributes: {ss.ctx}")

    b1, b2, b3, b4 = st.columns([1, 1, 1, 3])
    if art.get("samples", {}).get("legit"):
        b1.button("Legitimate sample", on_click=load_sample, args=("legit",))
    if art.get("samples", {}).get("fraud"):
        b2.button("Fraudulent sample", on_click=load_sample, args=("fraud",))
    b3.button("Reset", on_click=reset)

    if st.button("Run assessment", type="primary"):
        row = dict(ss.hidden_vals)
        for f in visible:
            row[f] = float(ss[f"in_{f}"])
        ss.p = float(predict(art, pd.DataFrame([row]))[0])

    st.write("")
    p = ss.p
    if p is None:
        st.markdown('<div class="res idle"><h2>Awaiting assessment</h2>'
                    'Enter values above, then select Run assessment.</div>',
                    unsafe_allow_html=True)
    else:
        fraud = p >= threshold
        st.markdown(
            f'<div class="res {"bad" if fraud else "good"}"><h2>'
            f'{"High risk: potential fraud" if fraud else "Low risk: transaction cleared"}'
            f' &nbsp;|&nbsp; {p:.1%}</h2>Fraud probability is {p:.1%}, '
            f'{"above" if fraud else "below"} the {threshold:.0%} alert threshold.</div>',
            unsafe_allow_html=True)
        st.progress(min(max(p, 0.0), 1.0))

elif page == "Batch Screening":
    header("Batch Screening", "Upload a file of transactions to assess every row at once.")
    up = st.file_uploader("Select CSV", type="csv")
    if up is not None:
        df = pd.read_csv(up)
        missing = [f for f in features if f not in df.columns]
        if missing:
            st.error("Missing columns in CSV: " + ", ".join(missing))
        else:
            df["fraud_probability"] = predict(art, df)
            df["prediction"] = (df["fraud_probability"] >= threshold).map(
                {True: "Fraud", False: "Safe"})
            n = int((df["prediction"] == "Fraud").sum())
            c1, c2, c3 = st.columns(3)
            c1.markdown(stat("Transactions screened", f"{len(df):,}"), unsafe_allow_html=True)
            c2.markdown(stat("Flagged as fraud", f"{n:,}",
                             color="#b91c1c" if n else "#15803d"), unsafe_allow_html=True)
            c3.markdown(stat("Fraud rate", f"{n / len(df):.2%}"), unsafe_allow_html=True)
            st.write("")
            top = df.sort_values("fraud_probability", ascending=False).head(500)
            show = pd.DataFrame({"Row #": top.index,
                                 "Fraud risk": top["fraud_probability"].map("{:.1%}".format),
                                 "Status": top["prediction"]})
            st.dataframe(show, use_container_width=True, hide_index=True)
            st.caption("Showing the 500 highest-risk transactions.")
            st.download_button("Export results", df.to_csv(index=False),
                               "fraud_predictions.csv", "text/csv")

else:
    m = art["metrics"]
    cm = m["cm"]
    header("Model Performance",
           "Evaluated on 20% of the data held out during training (50% threshold).")
    try:
        fr = m["report"].loc["1"]
        prec, rec = f"{fr['precision']:.1%}", f"{fr['recall']:.1%}"
    except KeyError:
        prec = rec = "-"
    c = st.columns(4)
    c[0].markdown(stat("Overall score", f"{m['roc_auc']:.1%}", "ROC-AUC", ACCENT), unsafe_allow_html=True)
    c[1].markdown(stat("Fraud focus score", f"{m['pr_auc']:.1%}", "PR-AUC", ACCENT), unsafe_allow_html=True)
    c[2].markdown(stat("Precision", prec, "Correct when flagging fraud"), unsafe_allow_html=True)
    c[3].markdown(stat("Recall", rec, "Share of real fraud caught", "#15803d"), unsafe_allow_html=True)

    st.write("")
    st.subheader("Test results breakdown")
    t = st.columns(2)
    tiles = [(cm[0][0], "Correctly cleared", "good"), (cm[0][1], "False alarm", "bad"),
             (cm[1][0], "Missed fraud", "bad"), (cm[1][1], "Fraud caught", "good")]
    for i, (val, cap, cls) in enumerate(tiles):
        t[i % 2].markdown(
            f'<div class="res {cls}" style="margin-bottom:12px"><h2>{int(val):,}</h2>{cap}</div>',
            unsafe_allow_html=True)
    st.subheader("Detailed metrics (0 = safe, 1 = fraud)")
    st.dataframe(m["report"].round(3), use_container_width=True)
