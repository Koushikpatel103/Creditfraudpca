"""
detection.py
Three complementary anomaly detection methods:
  1. PCA Reconstruction Error   – linear subspace method
  2. Isolation Forest           – tree-based, fast on high-dim data
  3. DBSCAN                     – density-based, works on PCA embeddings
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import MinMaxScaler


# ── 1. PCA ─────────────────────────────────────────────────────────────────────

def run_pca(X_scaled, n_components=2, reconstruction_components=10):
    """
    Fit PCA, return 2D embedding + per-sample reconstruction error.
    reconstruction_components: # PCs used to reconstruct (more = less error for normal)
    """
    # Full PCA for reconstruction
    n_comp_recon = min(reconstruction_components, X_scaled.shape[1], X_scaled.shape[0])
    pca_recon = PCA(n_components=n_comp_recon, random_state=42)
    X_recon_latent = pca_recon.fit_transform(X_scaled)
    X_reconstructed = pca_recon.inverse_transform(X_recon_latent)
    recon_error = np.mean((X_scaled - X_reconstructed) ** 2, axis=1)

    # 2D PCA for visualisation
    pca_2d = PCA(n_components=2, random_state=42)
    embedding_2d = pca_2d.fit_transform(X_scaled)

    # 3D for extra tab
    pca_3d = PCA(n_components=min(3, X_scaled.shape[1]), random_state=42)
    embedding_3d = pca_3d.fit_transform(X_scaled)

    explained = pca_2d.explained_variance_ratio_
    explained_recon = pca_recon.explained_variance_ratio_

    return {
        'embedding_2d': embedding_2d,
        'embedding_3d': embedding_3d,
        'recon_error': recon_error,
        'explained_2d': explained,
        'explained_recon': explained_recon,
        'pca_2d': pca_2d,
        'pca_recon': pca_recon,
    }


# ── 2. Isolation Forest ────────────────────────────────────────────────────────

def run_isolation_forest(X_scaled, contamination=0.02, n_estimators=200, random_state=42):
    """Returns anomaly flag (-1=anomaly, 1=normal) and raw decision scores."""
    iso = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    iso.fit(X_scaled)
    flags  = iso.predict(X_scaled)          # -1 or 1
    scores = iso.decision_function(X_scaled)  # higher = more normal

    # Normalise score to [0,1] where 1 = most anomalous
    fraud_score = MinMaxScaler().fit_transform(-scores.reshape(-1, 1)).ravel()
    return flags, fraud_score, iso


# ── 3. DBSCAN ─────────────────────────────────────────────────────────────────

def run_dbscan(embedding_2d, eps=0.8, min_samples=10):
    """Run DBSCAN on the 2D PCA embedding. Label -1 = noise/anomaly."""
    db = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1)
    db_labels = db.fit_predict(embedding_2d)
    return db_labels, db


# ── Combined fraud score ───────────────────────────────────────────────────────

def combined_score(recon_error, iso_fraud_score, db_labels):
    """
    Weighted ensemble of the three signals → final fraud_score in [0,1].
    DBSCAN noise (−1) is treated as anomalous.
    """
    recon_norm = MinMaxScaler().fit_transform(recon_error.reshape(-1, 1)).ravel()
    db_signal  = (db_labels == -1).astype(float)   # 1 if noise

    score = 0.35 * recon_norm + 0.45 * iso_fraud_score + 0.20 * db_signal
    return np.clip(score, 0, 1)


# ── Threshold → binary label ───────────────────────────────────────────────────

def predict_labels(fraud_score, threshold=0.5):
    return (fraud_score >= threshold).astype(int)
