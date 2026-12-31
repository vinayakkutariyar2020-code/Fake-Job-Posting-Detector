import json
import re
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Fake Job Posting Detector",
    page_icon="🛡️",
    layout="wide"
)

@st.cache_resource
def load_artifacts():
    model = joblib.load("fake_job_pipeline.pkl")
    word_weights = joblib.load("word_weights.pkl")
    with open("model_meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    return model, word_weights, meta

try:
    model, word_weights, meta = load_artifacts()
    threshold = float(meta["threshold"])
except Exception as e:
    st.error(f"Could not load model files: {e}")
    st.stop()

RED_FLAG_PATTERNS = {
    "Upfront Payment / Fee": r"(registration fee|security deposit|pay rs\.?|pay ₹|training fee|refundable deposit|\bpay\b.*fee)",
    "Off-Platform Contact": r"(whatsapp|telegram|gmail\.com|yahoo\.com|call immediately|dm for details)",
    "Unrealistic Earnings": r"(earn \$?\d{4,}|weekly pay|daily payout|no experience.*high salary|easy money)",
    "Selection Bait / Urgency": r"(congratulations.*selected|you are selected|urgent hiring|limited seats)"
}

def clean_text(text: str) -> str:
    if not text:
        return ""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " urltoken ", text)
    text = re.sub(r"\S+@\S+", " emailtoken ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def predict_posting(raw_text, telecommuting, has_logo, has_questions, has_profile, has_salary):
    cleaned = clean_text(raw_text)
    row = pd.DataFrame([{
        "clean_text": cleaned,
        "telecommuting": int(telecommuting),
        "has_company_logo": int(has_logo),
        "has_questions": int(has_questions),
        "has_company_profile": int(has_profile),
        "has_salary_range": int(has_salary),
    }])
    ml_prob = float(model.predict_proba(row)[0, 1])
    flags = [name for name, pat in RED_FLAG_PATTERNS.items() if re.search(pat, raw_text.lower())]

    if ml_prob >= threshold:
        verdict = "FAKE"
        source = "ML Model Flagged"
    elif len(flags) >= 2:
        verdict = "FAKE / HIGH RISK"
        source = "Red-Flag Rule Layer Triggered"
    elif len(flags) == 1:
        verdict = "SUSPICIOUS"
        source = "Single Red-Flag Warning"
    else:
        verdict = "REAL"
        source = "No Fraud Signals Detected"

    tokens = set(cleaned.split())
    fake_hits = sorted(
        [(w, word_weights[w]) for w in tokens if w in word_weights and word_weights[w] > 0.8],
        key=lambda x: x[1], reverse=True
    )[:8]
    real_hits = sorted(
        [(w, word_weights[w]) for w in tokens if w in word_weights and word_weights[w] < -0.8],
        key=lambda x: x[1]
    )[:8]
    return verdict, source, ml_prob, flags, fake_hits, real_hits

st.title("🛡️ Fake Job Posting Detector")
st.caption("Hybrid AI/ML & NLP Fraud Detection System • Calibrated LinearSVC (TF-IDF + Structured Signals) + Rule-Based Scam Shield")

tab1, tab2, tab3 = st.tabs(["🔍 Single Job Check", "📂 Batch CSV Check", "📊 Model Performance"])

with tab1:
    col_in, col_out = st.columns([1.3, 1])

    with col_in:
        st.subheader("Enter Job Posting Details")
        s1, s2, s3 = st.columns(3)
        default_text = st.session_state.get("sample_text", "")
        if s1.button("Try India Fee Scam"):
            default_text = "Congratulations! You are selected for Work From Home Data Entry Operator. Earn Rs 35000 monthly with no experience. Pay Rs 499 refundable registration fee to confirm your seat. Contact on WhatsApp immediately."
            st.session_state["sample_text"] = default_text
        if s2.button("Try Global Scam"):
            default_text = "Urgent hiring! Work from home data entry. Earn $5000 weekly. No experience required. Contact on WhatsApp and pay refundable deposit."
            st.session_state["sample_text"] = default_text
        if s3.button("Try Legit Job"):
            default_text = "Junior Python Developer at TCS, Bengaluru. Looking for BCA/B.Tech graduates with strong fundamentals in Python, SQL, and REST APIs. Full-time role with standard interview process, health insurance, and annual bonus."
            st.session_state["sample_text"] = default_text

        job_text = st.text_area(
            "Paste job title, company profile, description, and requirements:",
            value=default_text,
            height=200,
            placeholder="Paste any job posting here..."
        )

        st.markdown("**Optional Structured Signals:**")
        c1, c2, c3 = st.columns(3)
        has_logo = c1.checkbox("Has Company Logo", value=True)
        has_profile = c2.checkbox("Has Company Profile", value=True)
        has_questions = c3.checkbox("Has Screening Questions", value=False)
        c4, c5 = st.columns(2)
        has_salary = c4.checkbox("Salary Range Mentioned", value=True)
        telecommuting = c5.checkbox("Work From Home / Remote", value=False)

        analyze_btn = st.button("🚀 Analyze Job Posting", type="primary", use_container_width=True)

    with col_out:
        st.subheader("Detection Result")
        if analyze_btn:
            if not job_text.strip():
                st.warning("Please paste a job posting first.")
            else:
                verdict, source, ml_prob, flags, fake_hits, real_hits = predict_posting(
                    job_text, telecommuting, has_logo, has_questions, has_profile, has_salary
                )
                if verdict in ("FAKE", "FAKE / HIGH RISK"):
                    st.error(f"### 🚨 {verdict}\n**Reason:** {source}")
                elif verdict == "SUSPICIOUS":
                    st.warning(f"### ⚠️ {verdict}\n**Reason:** {source}")
                else:
                    st.success(f"### ✅ {verdict}\n**Reason:** {source}")

                st.metric("ML Model Fake Probability", f"{ml_prob*100:.1f}%", f"Threshold: {threshold*100:.1f}%")
                st.progress(min(max(ml_prob, 0.0), 1.0))

                if flags:
                    st.markdown("**🚩 Red-Flag Rule Alerts:**")
                    for fl in flags:
                        st.markdown(f"- {fl}")
                if fake_hits:
                    st.markdown("**🔴 Suspicious Keywords:** " + ", ".join([f"`{w}`" for w, _ in fake_hits]))
                if real_hits:
                    st.markdown("**🟢 Legitimate Keywords:** " + ", ".join([f"`{w}`" for w, _ in real_hits]))
        else:
            st.info("Paste a job posting or click a sample button on the left, then hit **Analyze Job Posting**.")

with tab2:
    st.subheader("Batch Check Multiple Job Postings (CSV)")
    st.write("Upload a CSV with a `text` column.")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded:
        batch_df = pd.read_csv(uploaded)
        if "text" not in batch_df.columns:
            st.error("CSV must contain a `text` column.")
        else:
            preds_list = []
            for _, r in batch_df.iterrows():
                v, src, p, fls, _, _ = predict_posting(
                    str(r.get("text", "")),
                    r.get("telecommuting", 0),
                    r.get("has_company_logo", 0),
                    r.get("has_questions", 0),
                    r.get("has_company_profile", 0),
                    r.get("has_salary_range", 0),
                )
                preds_list.append({
                    "Verdict": v,
                    "ML Risk (%)": round(p * 100, 1),
                    "Red Flags": ", ".join(fls) if fls else "None"
                })
            out_df = pd.concat([batch_df.reset_index(drop=True), pd.DataFrame(preds_list)], axis=1)
            st.dataframe(out_df, use_container_width=True)
            st.download_button(
                "⬇️ Download Results CSV",
                out_df.to_csv(index=False).encode("utf-8"),
                "fraud_detection_results.csv",
                "text/csv"
            )

with tab3:
    st.subheader("Verified Model Evaluation Metrics")
    m = meta["metrics"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Accuracy", f"{m['accuracy']*100:.2f}%")
    k2.metric("Precision (Fake)", f"{m['precision_fake']*100:.2f}%")
    k3.metric("Recall (Fake)", f"{m['recall_fake']*100:.2f}%")
    k4.metric("F1-Score (Fake)", f"{m['f1_fake']:.4f}")
    st.markdown(f"""
    - **Algorithm:** `{meta['model_name']}`
    - **Dataset:** EMSCAD — `{meta['dataset_rows_raw']:,}` raw postings (`{meta['dataset_rows_clean']:,}` unique)
    - **ROC-AUC:** `{m['roc_auc']:.4f}` | **PR-AUC:** `{m['pr_auc']:.4f}` | **Threshold:** `{meta['threshold']}`
    - **Confusion Matrix (Test Set):** `TN={m['tn']}`, `FP={m['fp']}`, `FN={m['fn']}`, `TP={m['tp']}`
    """)
