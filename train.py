"""Optional: print model quality locally. The app trains itself on start-up,
so Streamlit Cloud needs no model.joblib (avoids scikit-learn version mismatch)."""
from core import load_data, train

df = load_data()
info = train(df)
print(f"Orders: {len(df)} | Return rate: {info['base_rate']:.1%}")
print(f"ROC-AUC (5x5 CV): {info['auc_mean']:.3f} +/- {info['auc_std']:.3f}")
print(f"Top-20% riskiest orders catch {info['capture_top20']:.0%} of returns")
