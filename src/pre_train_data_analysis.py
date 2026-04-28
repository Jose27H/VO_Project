"""
01_full_analysis.py
-------------------
Reproduces all baseline analysis results for the VO uncertainty paper.
Run from the VO_Project directory.
"""

import h5py
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
import os

os.makedirs('figures', exist_ok=True)
os.makedirs('results', exist_ok=True)

PATHS = {
    'Phase1 (stationary)':      'datasets/Phase1_Kochis.hdf5',
    'Phase2 (indoor driving)':  'datasets/Phase2_Kochis.hdf5',
    'Phase3 (outdoor driving)': 'datasets/Phase3_Kochis.hdf5',
}

# ── Load all data ─────────────────────────────────────────────────
print("Loading datasets...")
all_servos, all_twists, all_labels, all_sessions = [], [], [], []

for name, path in PATHS.items():
    with h5py.File(path, 'r') as f:
        n = f['labels'].shape[0]
        all_servos.append(f['servos'][:])
        all_twists.append(f['twists'][:])
        all_labels.append(f['labels'][:])
        all_sessions.extend([name] * n)

servos      = np.concatenate(all_servos)
twists      = np.concatenate(all_twists)
labels      = np.concatenate(all_labels)
sessions    = np.array(all_sessions)

# ── Dataset summary ───────────────────────────────────────────────
print("\nDATASET SUMMARY")
print("="*60)
for name, path in PATHS.items():
    mask    = sessions == name
    n       = mask.sum()
    lbls    = labels[mask]
    useful  = ((lbls > 0.0) & (lbls < 0.99)).sum()
    at_zero = (lbls == 0.0).sum()
    at_one  = (lbls >= 0.99).sum()
    pan     = servos[mask, 0]
    left_U  = lbls[pan < 0.3].mean() if (pan < 0.3).sum() > 10 else float('nan')
    right_U = lbls[pan > 0.7].mean() if (pan > 0.7).sum() > 10 else float('nan')
    print(f"\n{name}")
    print(f"  Samples     : {n} (~{n/30/60:.1f} min)")
    print(f"  Useful      : {useful} ({useful/n*100:.0f}%)")
    print(f"  at_zero     : {at_zero/n*100:.1f}%  at_one: {at_one/n*100:.1f}%")
    print(f"  Label       : mean={lbls.mean():.3f}  std={lbls.std():.3f}")
    print(f"  Right-left U: {right_U-left_U:+.3f}  (left={left_U:.3f} right={right_U:.3f})")

print(f"\nTOTAL: {len(labels)} samples")

# ── Linear baseline ───────────────────────────────────────────────
print("\nLINEAR BASELINE (no image)")
print("="*60)
X = np.concatenate([servos, twists], axis=1)
y = labels

X_train, X_test, y_train, y_test, s_train, s_test = train_test_split(
    X, y, sessions, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print(f"Overall MAE : {mean_absolute_error(y_test, y_pred):.3f}")
print(f"Overall R²  : {r2_score(y_test, y_pred):.3f}")
print("\nCoefficients:")
for name, coef in zip(['pan','tilt','linear_vel','angular_vel'], model.coef_):
    print(f"  {name:15s}: {coef:+.3f}")
print(f"  {'intercept':15s}: {model.intercept_:+.3f}")

print("\nPer-session R²:")
for sess in PATHS.keys():
    mask = s_test == sess
    if mask.sum() > 10:
        r2 = r2_score(y_test[mask], y_pred[mask])
        print(f"  {sess}: R²={r2:.3f}  n={mask.sum()}")

# ── Figures ───────────────────────────────────────────────────────
# Label distributions
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (name, path) in zip(axes, PATHS.items()):
    with h5py.File(path, 'r') as f:
        lbls = f['labels'][:]
    ax.hist(lbls, bins=50, color='steelblue', edgecolor='white')
    ax.axvline(lbls.mean(), color='red', linestyle='--',
               label=f'mean={lbls.mean():.2f}')
    ax.set_title(name); ax.set_xlabel('uncertainty label')
    ax.set_ylabel('count'); ax.legend()
plt.tight_layout()
plt.savefig('figures/label_distributions.png', dpi=150)
plt.close()

# Linear baseline scatter
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].scatter(y_test, y_pred, s=1, alpha=0.3, color='steelblue')
axes[0].plot([0,1],[0,1],'r--', label='perfect')
axes[0].set_xlabel('actual'); axes[0].set_ylabel('predicted')
axes[0].set_title('Predicted vs Actual'); axes[0].legend()

errors = y_pred - y_test
axes[1].hist(errors, bins=50, color='steelblue', edgecolor='white')
axes[1].axvline(0, color='red', linestyle='--')
axes[1].set_title(f'Errors  mean={errors.mean():.3f}  std={errors.std():.3f}')
axes[1].set_xlabel('error')

r2s = []
labels_short = []
for sess in PATHS.keys():
    mask = s_test == sess
    if mask.sum() > 10:
        r2s.append(r2_score(y_test[mask], y_pred[mask]))
        labels_short.append(sess.split()[0])
axes[2].bar(labels_short, r2s, color=['steelblue','darkorange','green'])
axes[2].axhline(0.5, color='red', linestyle='--', label='overall R²=0.5')
axes[2].set_ylabel('R²'); axes[2].set_title('R² per session')
axes[2].set_ylim(0, 1); axes[2].legend()

plt.suptitle('Linear Baseline: No Image Input')
plt.tight_layout()
plt.savefig('figures/linear_baseline.png', dpi=150)
plt.close()

print("\nFigures saved to figures/")
print("Done.")