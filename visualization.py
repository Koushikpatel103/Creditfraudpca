"""
visualization.py
All chart-generation functions. Dark theme throughout.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D

# ── Palette ────────────────────────────────────────────────────────────────────
BG      = '#0d1117'
PANEL   = '#161b22'
LEGIT   = '#3fb950'   # green
FRAUD   = '#f85149'   # red
UNKNOWN = '#58a6ff'   # blue (when no ground truth)
GRID    = '#21262d'
TEXT    = '#c9d1d9'


def _dark_fig(w=10, h=5):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=TEXT, labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID)
    ax.grid(color=GRID, linewidth=0.5, linestyle='--', alpha=0.6)
    return fig, ax


# ── PCA 2D scatter ─────────────────────────────────────────────────────────────

def plot_pca_2d(embedding, fraud_score, true_labels, explained, threshold=0.5):
    fig, ax = _dark_fig(10, 6)

    predicted = (fraud_score >= threshold).astype(int)

    if true_labels is not None:
        colors = np.where(true_labels == 1, FRAUD, LEGIT)
        label_map = {LEGIT: 'Legitimate', FRAUD: 'Fraud (ground truth)'}
    else:
        colors = np.where(predicted == 1, FRAUD, LEGIT)
        label_map = {LEGIT: 'Normal', FRAUD: 'Flagged as Fraud'}

    # Plot normal first, then anomalies on top
    for c, lbl in label_map.items():
        mask = (colors == c)
        ax.scatter(embedding[mask, 0], embedding[mask, 1],
                   c=c, s=18, alpha=0.65, label=lbl, linewidths=0)

    ax.set_xlabel(f'PC1  ({explained[0]*100:.1f}% variance)', color=TEXT, fontsize=10)
    ax.set_ylabel(f'PC2  ({explained[1]*100:.1f}% variance)', color=TEXT, fontsize=10)
    ax.set_title('PCA 2D  —  Transaction Space', color=TEXT, fontsize=13, pad=10)
    legend = ax.legend(facecolor=PANEL, labelcolor=TEXT, framealpha=0.9, fontsize=9)
    plt.tight_layout()
    return fig


# ── Fraud score distribution ───────────────────────────────────────────────────

def plot_score_distribution(fraud_score, true_labels, threshold=0.5):
    fig, ax = _dark_fig(10, 4)

    if true_labels is not None:
        ax.hist(fraud_score[true_labels == 0], bins=60, color=LEGIT,
                alpha=0.6, label='Legitimate', density=True)
        ax.hist(fraud_score[true_labels == 1], bins=30, color=FRAUD,
                alpha=0.75, label='Fraud', density=True)
    else:
        ax.hist(fraud_score, bins=60, color=UNKNOWN, alpha=0.7, density=True, label='All transactions')

    ax.axvline(threshold, color='#e3b341', linewidth=2, linestyle='--', label=f'Threshold ({threshold:.2f})')
    ax.set_xlabel('Fraud Score', color=TEXT, fontsize=10)
    ax.set_ylabel('Density', color=TEXT, fontsize=10)
    ax.set_title('Fraud Score Distribution', color=TEXT, fontsize=13, pad=10)
    ax.legend(facecolor=PANEL, labelcolor=TEXT, framealpha=0.9, fontsize=9)
    plt.tight_layout()
    return fig


# ── Reconstruction error ───────────────────────────────────────────────────────

def plot_recon_error(recon_error, true_labels, threshold_pct=95):
    fig, ax = _dark_fig(10, 4)

    thresh = np.percentile(recon_error, threshold_pct)

    if true_labels is not None:
        ax.scatter(np.where(true_labels == 0)[0],
                   recon_error[true_labels == 0],
                   c=LEGIT, s=8, alpha=0.5, label='Legitimate')
        ax.scatter(np.where(true_labels == 1)[0],
                   recon_error[true_labels == 1],
                   c=FRAUD, s=20, alpha=0.8, label='Fraud', zorder=3)
    else:
        ax.scatter(range(len(recon_error)), recon_error,
                   c=UNKNOWN, s=8, alpha=0.5, label='All transactions')

    ax.axhline(thresh, color='#e3b341', linewidth=1.5, linestyle='--',
               label=f'{threshold_pct}th percentile threshold')
    ax.set_xlabel('Transaction index', color=TEXT, fontsize=10)
    ax.set_ylabel('Reconstruction MSE', color=TEXT, fontsize=10)
    ax.set_title('PCA Reconstruction Error per Transaction', color=TEXT, fontsize=13, pad=10)
    ax.legend(facecolor=PANEL, labelcolor=TEXT, framealpha=0.9, fontsize=9)
    plt.tight_layout()
    return fig


# ── DBSCAN noise scatter ───────────────────────────────────────────────────────

def plot_dbscan(embedding, db_labels):
    fig, ax = _dark_fig(10, 6)

    unique_labels = sorted(set(db_labels))
    import matplotlib
    n_colors = max(len(unique_labels) - 1, 1)
    cmap = matplotlib.colormaps['tab20'].resampled(n_colors)

    for i, lbl in enumerate(unique_labels):
        mask = db_labels == lbl
        if lbl == -1:
            ax.scatter(embedding[mask, 0], embedding[mask, 1],
                       c=FRAUD, s=25, alpha=0.85, marker='x',
                       linewidths=1, label='Noise / Anomaly', zorder=3)
        else:
            c = mcolors.to_hex(cmap(i))
            ax.scatter(embedding[mask, 0], embedding[mask, 1],
                       c=c, s=14, alpha=0.55, label=f'Cluster {lbl}', linewidths=0)

    ax.set_xlabel('PC1', color=TEXT, fontsize=10)
    ax.set_ylabel('PC2', color=TEXT, fontsize=10)
    ax.set_title('DBSCAN Clusters on PCA Embedding', color=TEXT, fontsize=13, pad=10)
    handles, labels = ax.get_legend_handles_labels()
    # Show at most 8 legend entries to keep it clean
    ax.legend(handles[:8], labels[:8], facecolor=PANEL, labelcolor=TEXT,
              framealpha=0.9, fontsize=9)
    plt.tight_layout()
    return fig


# ── Amount vs fraud score ──────────────────────────────────────────────────────

def plot_amount_vs_score(amounts, fraud_score, threshold=0.5):
    fig, ax = _dark_fig(10, 5)

    colors = np.where(fraud_score >= threshold, FRAUD, LEGIT)
    ax.scatter(amounts, fraud_score, c=colors, s=15, alpha=0.6, linewidths=0)

    ax.axhline(threshold, color='#e3b341', linewidth=1.5, linestyle='--',
               label=f'Threshold ({threshold:.2f})')
    ax.set_xlabel('Transaction Amount ($)', color=TEXT, fontsize=10)
    ax.set_ylabel('Fraud Score', color=TEXT, fontsize=10)
    ax.set_title('Transaction Amount vs Fraud Score', color=TEXT, fontsize=13, pad=10)

    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=LEGIT,  markersize=8, label='Normal'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=FRAUD, markersize=8, label='Flagged'),
        Line2D([0], [0], color='#e3b341', linestyle='--', label='Threshold'),
    ]
    ax.legend(handles=legend_elements, facecolor=PANEL, labelcolor=TEXT,
              framealpha=0.9, fontsize=9)
    plt.tight_layout()
    return fig


# ── Explained variance scree plot ─────────────────────────────────────────────

def plot_explained_variance(explained_recon):
    fig, ax = _dark_fig(8, 4)

    cumulative = np.cumsum(explained_recon) * 100
    individual = explained_recon * 100
    x = np.arange(1, len(individual) + 1)

    ax.bar(x, individual, color=UNKNOWN, alpha=0.7, label='Individual')
    ax.plot(x, cumulative, color='#e3b341', marker='o', markersize=5,
            linewidth=2, label='Cumulative')
    ax.axhline(95, color=FRAUD, linestyle='--', linewidth=1, alpha=0.7, label='95% threshold')

    ax.set_xlabel('Principal Component', color=TEXT, fontsize=10)
    ax.set_ylabel('Explained Variance (%)', color=TEXT, fontsize=10)
    ax.set_title('Scree Plot — PCA Explained Variance', color=TEXT, fontsize=13, pad=10)
    ax.legend(facecolor=PANEL, labelcolor=TEXT, framealpha=0.9, fontsize=9)
    plt.tight_layout()
    return fig


# ── Confusion matrix (if ground truth available) ──────────────────────────────

def plot_confusion(true_labels, predicted_labels):
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(true_labels, predicted_labels)

    fig, ax = plt.subplots(figsize=(5, 4))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)

    im = ax.imshow(cm, cmap='Blues', aspect='auto')
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(['Normal', 'Fraud'], color=TEXT)
    ax.set_yticklabels(['Normal', 'Fraud'], color=TEXT)
    ax.set_xlabel('Predicted', color=TEXT); ax.set_ylabel('Actual', color=TEXT)
    ax.set_title('Confusion Matrix', color=TEXT, fontsize=12, pad=8)

    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                    color='white', fontsize=16, fontweight='bold')
    plt.tight_layout()
    return fig