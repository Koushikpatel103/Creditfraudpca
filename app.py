"""
app.py  –  Credit Card Fraud Anomaly Detection Dashboard
Algorithms: PCA Reconstruction Error · Isolation Forest · DBSCAN
"""

import io
import streamlit as st
import pandas as pd
import numpy as np

from preprocessing import load_data, validate, preprocess
from detection import (
    run_pca, run_isolation_forest, run_dbscan,
    combined_score, predict_labels,
)
from visualization import (
    plot_pca_2d, plot_score_distribution, plot_recon_error,
    plot_dbscan, plot_amount_vs_score, plot_explained_variance, plot_confusion,
)

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Fraud Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Metric cards */
    .kpi-card {
        background: #161b22;
        border-radius: 10px;
        padding: 18px 22px;
        text-align: center;
        border-top: 3px solid;
    }
    .kpi-val  { font-size: 2rem; font-weight: 700; line-height: 1.1; }
    .kpi-lbl  { font-size: 0.78rem; color: #8b949e; margin-top: 5px; }

    /* Alert banners */
    .alert-high {
        background: rgba(248,81,73,0.12);
        border-left: 4px solid #f85149;
        border-radius: 6px;
        padding: 10px 16px;
        margin-bottom: 8px;
        font-size: 0.88rem;
    }
    .alert-low {
        background: rgba(63,185,80,0.12);
        border-left: 4px solid #3fb950;
        border-radius: 6px;
        padding: 10px 16px;
        margin-bottom: 8px;
        font-size: 0.88rem;
    }
    .sec-title { font-size: 1rem; font-weight: 600; color: #e6edf3; margin-bottom: 6px; }
    div[data-testid="stDataFrame"] { border-radius: 8px; overflow: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Header ─────────────────────────────────────────────────────────────────────
st.title("🔍 Credit Card Fraud Detection")
st.caption("Unsupervised anomaly detection using PCA · Isolation Forest · DBSCAN")
st.divider()

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")

    uploaded = st.file_uploader(
        "Upload transaction CSV",
        type=["csv"],
        help="Expects: Time, V1–V28, Amount, Class (optional)",
    )
    st.markdown("---")

    st.subheader("Detection parameters")
    contamination = st.slider(
        "Expected fraud rate (%)", 0.5, 10.0, 2.0, 0.5,
        help="Used by Isolation Forest"
    ) / 100

    threshold = st.slider(
        "Fraud score threshold", 0.10, 0.90, 0.50, 0.05,
        help="Transactions above this are flagged"
    )

    recon_components = st.slider(
        "PCA reconstruction components", 2, 20, 10,
        help="More components → lower reconstruction error for all transactions"
    )

    dbscan_eps = st.slider("DBSCAN  ε (neighbourhood size)", 0.2, 3.0, 0.8, 0.1)
    dbscan_min = st.slider("DBSCAN  min_samples", 3, 30, 10)

    st.markdown("---")
    st.info("Use the default dataset or upload a Kaggle-style creditcard.csv.")

# ── Load & validate ────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Running detection pipeline…")
def run_pipeline(file_bytes, contamination, recon_components, dbscan_eps, dbscan_min):
    path = io.BytesIO(file_bytes) if file_bytes else "data/creditcard.csv"
    df = load_data(path)
    valid, msg, feature_cols = validate(df)
    if not valid:
        return None, msg, None, None, None, None, None, None, None

    X_raw, X_scaled, scaler, amounts, times, true_labels = preprocess(df, feature_cols)

    pca_result  = run_pca(X_scaled, n_components=2, reconstruction_components=recon_components)
    iso_flags, iso_score, iso_model = run_isolation_forest(
        X_scaled, contamination=contamination
    )
    db_labels, _ = run_dbscan(pca_result['embedding_2d'], eps=dbscan_eps, min_samples=dbscan_min)

    f_score = combined_score(pca_result['recon_error'], iso_score, db_labels)

    return df, "OK", feature_cols, pca_result, iso_flags, db_labels, f_score, amounts, times, true_labels


file_bytes = uploaded.read() if uploaded else None
result = run_pipeline(file_bytes, contamination, recon_components, dbscan_eps, dbscan_min)

df, msg, feature_cols, pca_result, iso_flags, db_labels, f_score, amounts, times, true_labels = (
    result if len(result) == 10 else (None,) * 10
)

if df is None:
    st.error(f"❌ {msg}")
    st.stop()

predicted = predict_labels(f_score, threshold)
n_total   = len(f_score)
n_flagged = int(predicted.sum())
n_normal  = n_total - n_flagged
flag_rate = n_flagged / n_total * 100

# ── KPI row ────────────────────────────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns(5)
for col, val, lbl, color in [
    (c1, f"{n_total:,}",         "Total Transactions", "#58a6ff"),
    (c2, f"{n_flagged:,}",       "Flagged as Fraud",   "#f85149"),
    (c3, f"{n_normal:,}",        "Normal",             "#3fb950"),
    (c4, f"{flag_rate:.1f}%",    "Flag Rate",          "#e3b341"),
    (c5, f"{len(feature_cols)}", "Features Used",      "#bc8cff"),
]:
    col.markdown(f"""
    <div class="kpi-card" style="border-color:{color}">
        <div class="kpi-val" style="color:{color}">{val}</div>
        <div class="kpi-lbl">{lbl}</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Accuracy banner (only when ground truth available) ────────────────────────
if true_labels is not None:
    from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
    prec  = precision_score(true_labels, predicted, zero_division=0)
    rec   = recall_score(true_labels, predicted, zero_division=0)
    f1    = f1_score(true_labels, predicted, zero_division=0)
    auc   = roc_auc_score(true_labels, f_score)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Precision",  f"{prec*100:.1f}%")
    m2.metric("Recall",     f"{rec*100:.1f}%")
    m3.metric("F1 Score",   f"{f1*100:.1f}%")
    m4.metric("ROC-AUC",    f"{auc:.3f}")
    st.divider()

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📡 PCA View",
    "🌲 Isolation Forest",
    "🔵 DBSCAN",
    "📊 Score Analysis",
    "📋 Transaction Table",
])

# ── Tab 1: PCA ─────────────────────────────────────────────────────────────────
with tab1:
    left, right = st.columns([3, 2])
    with left:
        st.markdown('<div class="sec-title">PCA 2D — Transaction Space</div>', unsafe_allow_html=True)
        st.pyplot(
            plot_pca_2d(pca_result['embedding_2d'], f_score, true_labels,
                        pca_result['explained_2d'], threshold),
            use_container_width=True,
        )
    with right:
        st.markdown('<div class="sec-title">Scree Plot</div>', unsafe_allow_html=True)
        st.pyplot(plot_explained_variance(pca_result['explained_recon']), use_container_width=True)

    st.markdown('<div class="sec-title">PCA Reconstruction Error</div>', unsafe_allow_html=True)
    st.pyplot(plot_recon_error(pca_result['recon_error'], true_labels), use_container_width=True)
    st.caption("Fraudulent transactions are poorly reconstructed from the principal subspace — they appear as outliers.")

# ── Tab 2: Isolation Forest ────────────────────────────────────────────────────
with tab2:
    st.markdown('<div class="sec-title">Isolation Forest — Fraud Score vs Amount</div>', unsafe_allow_html=True)
    st.pyplot(plot_amount_vs_score(amounts, f_score, threshold), use_container_width=True)

    iso_anomaly_count = int((iso_flags == -1).sum())
    st.info(
        f"Isolation Forest flagged **{iso_anomaly_count}** transactions as anomalous "
        f"(contamination = {contamination*100:.1f}%)."
    )

    if true_labels is not None:
        st.markdown('<div class="sec-title">Confusion Matrix</div>', unsafe_allow_html=True)
        col_a, col_b = st.columns([1, 2])
        with col_a:
            st.pyplot(plot_confusion(true_labels, predicted), use_container_width=True)
        with col_b:
            tp = int(((predicted == 1) & (true_labels == 1)).sum())
            fp = int(((predicted == 1) & (true_labels == 0)).sum())
            fn = int(((predicted == 0) & (true_labels == 1)).sum())
            tn = int(((predicted == 0) & (true_labels == 0)).sum())
            st.markdown(f"""
            | Metric | Value |
            |---|---|
            | True Positives (fraud caught) | **{tp}** |
            | False Positives (false alarms) | **{fp}** |
            | False Negatives (missed fraud) | **{fn}** |
            | True Negatives (correct clears) | **{tn}** |
            """)

# ── Tab 3: DBSCAN ─────────────────────────────────────────────────────────────
with tab3:
    st.markdown('<div class="sec-title">DBSCAN Clusters on PCA Embedding</div>', unsafe_allow_html=True)
    st.pyplot(plot_dbscan(pca_result['embedding_2d'], db_labels), use_container_width=True)

    n_clusters = len(set(db_labels)) - (1 if -1 in db_labels else 0)
    n_noise    = int((db_labels == -1).sum())
    col1, col2 = st.columns(2)
    col1.metric("DBSCAN Clusters Found",  n_clusters)
    col2.metric("Noise Points (anomalies)", n_noise)
    st.caption(f"ε = {dbscan_eps}  |  min_samples = {dbscan_min}  — Points labelled −1 are not in any dense cluster.")

# ── Tab 4: Score analysis ──────────────────────────────────────────────────────
with tab4:
    st.markdown('<div class="sec-title">Fraud Score Distribution</div>', unsafe_allow_html=True)
    st.pyplot(plot_score_distribution(f_score, true_labels, threshold), use_container_width=True)

    st.markdown('<div class="sec-title">Score Breakdown by Method</div>', unsafe_allow_html=True)
    score_df = pd.DataFrame({
        'PCA Recon Error (normalised)': np.round(
            (pca_result['recon_error'] - pca_result['recon_error'].min()) /
            (pca_result['recon_error'].max() - pca_result['recon_error'].min() + 1e-9), 3),
        'Isolation Forest Score':  np.round(f_score, 3),
        'DBSCAN Noise':            (db_labels == -1).astype(int),
        'Combined Fraud Score':    np.round(f_score, 3),
        'Flagged':                 predicted,
    })
    st.dataframe(score_df.describe().round(3), use_container_width=True)

# ── Tab 5: Transaction table ───────────────────────────────────────────────────
with tab5:
    st.markdown('<div class="sec-title">Transaction Records</div>', unsafe_allow_html=True)

    show_only = st.radio("Show", ["All", "Flagged only", "Normal only"], horizontal=True)

    out_df = df[['Time', 'Amount']].copy()
    out_df['Fraud_Score']  = np.round(f_score, 4)
    out_df['Flagged']      = predicted
    out_df['IF_Anomaly']   = (iso_flags == -1).astype(int)
    out_df['DBSCAN_Noise'] = (db_labels == -1).astype(int)
    if true_labels is not None:
        out_df['True_Class'] = true_labels

    if show_only == "Flagged only":
        out_df = out_df[out_df['Flagged'] == 1]
    elif show_only == "Normal only":
        out_df = out_df[out_df['Flagged'] == 0]

    out_df = out_df.sort_values('Fraud_Score', ascending=False).reset_index(drop=True)
    st.caption(f"Showing {len(out_df):,} transactions")

    # Colour Fraud_Score column
    def colour_score(val):
        if val >= 0.75: return 'background-color: rgba(248,81,73,0.25)'
        if val >= 0.50: return 'background-color: rgba(227,179,65,0.20)'
        return ''

    st.dataframe(
        out_df.style.applymap(colour_score, subset=['Fraud_Score']),
        use_container_width=True,
        height=440,
    )

    csv_bytes = out_df.to_csv(index=False).encode('utf-8')
    st.download_button("⬇️ Download results as CSV", csv_bytes, "fraud_results.csv", "text/csv")

# ── Footer ─────────────────────────────────────────────────────────────────────
st.divider()
st.caption("Algorithms: PCA Reconstruction Error · Isolation Forest · DBSCAN  |  Built with Streamlit & Scikit-learn")
