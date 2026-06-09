"""
Generates a synthetic credit card transaction dataset that mirrors the
structure of the Kaggle Credit Card Fraud Detection dataset.

Features: Time, V1-V28 (PCA-like), Amount, Class (0=legit, 1=fraud)
~5000 transactions, ~2% fraud  (realistic class imbalance)
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N_LEGIT  = 4900
N_FRAUD  = 100

def make_legit(n):
    data = {}
    data['Time'] = np.sort(np.random.uniform(0, 172800, n))  # 48-hour window
    # V1-V28: correlated normal features for legitimate transactions
    cov = np.eye(28) + 0.15 * np.random.randn(28, 28)
    cov = cov @ cov.T  # make positive-definite
    vfeats = np.random.multivariate_normal(np.zeros(28), cov, n)
    for i in range(28):
        data[f'V{i+1}'] = vfeats[:, i]
    # Legit amounts: mostly small, right-skewed
    data['Amount'] = np.abs(np.random.lognormal(3.5, 1.2, n)).clip(0.5, 5000)
    data['Class'] = 0
    return pd.DataFrame(data)

def make_fraud(n):
    data = {}
    data['Time'] = np.random.uniform(0, 172800, n)
    # Fraudulent transactions: shifted means on several V features
    shifts = np.random.choice([-4, -3, 3, 4], 28)
    vfeats = np.random.randn(n, 28) * 1.5 + shifts
    for i in range(28):
        data[f'V{i+1}'] = vfeats[:, i]
    # Fraud amounts: often unusual (very small or oddly large)
    data['Amount'] = np.where(
        np.random.rand(n) < 0.5,
        np.random.uniform(0.5, 5, n),          # micro transactions
        np.random.uniform(800, 4000, n)         # large transactions
    )
    data['Class'] = 1
    return pd.DataFrame(data)

legit = make_legit(N_LEGIT)
fraud = make_fraud(N_FRAUD)
df = pd.concat([legit, fraud], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
df = df.round(4)
df.to_csv('creditcard.csv', index=False)
print(f"Dataset created: {len(df)} rows  |  Fraud: {df['Class'].sum()} ({df['Class'].mean()*100:.1f}%)")
