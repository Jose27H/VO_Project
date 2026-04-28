"""
03_generalisation_test.py
--------------------------
Tests whether the model generalises to unseen environments.

Train on Phase1 + Phase2 (indoor)
Test  on Phase3 (outdoor - never seen during training)

This is the honest test of whether the model learned general
principles about visual uncertainty, or just memorised the
indoor environments it was trained on.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_absolute_error, r2_score
import os
import time

os.makedirs('results', exist_ok=True)
os.makedirs('figures', exist_ok=True)

DEVICE     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH_SIZE = 128
EPOCHS     = 30
LR         = 1e-3
SEED       = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

print(f"Device: {DEVICE}")


# ── Dataset (same as before) ──────────────────────────────────────

class VODataset(Dataset):
    def __init__(self, paths):
        images_list, numbers_list, labels_list = [], [], []
        for path in paths:
            with h5py.File(path, 'r') as f:
                imgs   = f['images'][:]
                servos = f['servos'][:]
                twists = f['twists'][:]
                labels = f['labels'][:]
            images_list.append(imgs)
            numbers_list.append(np.concatenate([servos, twists], axis=1))
            labels_list.append(labels)
        self.images  = np.concatenate(images_list,  axis=0)
        self.numbers = np.concatenate(numbers_list, axis=0)
        self.labels  = np.concatenate(labels_list,  axis=0)
        print(f"  Loaded {len(self.labels):,} samples from {len(paths)} file(s)")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img   = torch.from_numpy(
            self.images[idx].astype(np.float32) / 255.0).permute(2, 0, 1)
        num   = torch.from_numpy(self.numbers[idx].astype(np.float32))
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return img, num, label


# ── Model (same as before) ────────────────────────────────────────

class ImageOnlyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(4480, 128), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1), nn.Sigmoid()
        )

    def forward(self, img, num):
        return self.head(self.cnn(img)).squeeze(1)


# ── Train function ────────────────────────────────────────────────

def train_model(model, train_loader, epochs=EPOCHS):
    optimiser = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, patience=3, factor=0.5)
    criterion = nn.MSELoss()
    t0 = time.time()

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for img, num, label in train_loader:
            img, num, label = img.to(DEVICE), num.to(DEVICE), label.to(DEVICE)
            optimiser.zero_grad()
            loss = criterion(model(img, num), label)
            loss.backward()
            optimiser.step()
            total_loss += loss.item() * len(label)
        avg_loss = total_loss / len(train_loader.dataset)
        scheduler.step(avg_loss)
        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1:2d}/{epochs}  "
                  f"loss={avg_loss:.4f}  ({time.time()-t0:.0f}s)")
    return model


def evaluate(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for img, num, label in loader:
            pred = model(img.to(DEVICE), num.to(DEVICE)).cpu().numpy()
            all_preds.append(pred)
            all_labels.append(label.numpy())
    preds  = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    return mean_absolute_error(labels, preds), r2_score(labels, preds), preds, labels


# ── Main ──────────────────────────────────────────────────────────

def main():

    # ── Test 1: Random split (baseline comparison) ────────────────
    print("\nTEST 1: Random split (all sessions mixed)")
    print("-"*45)
    all_data = VODataset([
        'datasets/Phase1_Kochis.hdf5',
        'datasets/Phase2_Kochis.hdf5',
        'datasets/Phase3_Kochis.hdf5',
    ])
    n       = len(all_data)
    n_train = int(0.80 * n)
    n_test  = n - n_train
    train_ds, test_ds = torch.utils.data.random_split(
        all_data, [n_train, n_test],
        generator=torch.Generator().manual_seed(SEED))

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                              shuffle=True,  num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=0)

    model1 = ImageOnlyModel().to(DEVICE)
    print("Training...")
    train_model(model1, train_loader)
    mae1, r2_1, preds1, labels1 = evaluate(model1, test_loader)
    print(f"Result: MAE={mae1:.4f}  R²={r2_1:.4f}")

    # ── Test 2: Leave session out (train indoor, test outdoor) ────
    print("\nTEST 2: Leave session out")
    print("  Train: Phase1 (stationary) + Phase2 (indoor driving)")
    print("  Test:  Phase3 (outdoor — never seen during training)")
    print("-"*45)

    train_data2 = VODataset([
        'datasets/Phase1_Kochis.hdf5',
        'datasets/Phase2_Kochis.hdf5',
    ])
    test_data2 = VODataset([
        'datasets/Phase3_Kochis.hdf5',
    ])

    train_loader2 = DataLoader(train_data2, batch_size=BATCH_SIZE,
                               shuffle=True,  num_workers=0)
    test_loader2  = DataLoader(test_data2,  batch_size=BATCH_SIZE,
                               shuffle=False, num_workers=0)

    model2 = ImageOnlyModel().to(DEVICE)
    print("Training...")
    train_model(model2, train_loader2)
    mae2, r2_2, preds2, labels2 = evaluate(model2, test_loader2)
    print(f"Result: MAE={mae2:.4f}  R²={r2_2:.4f}")

    # ── Test 3: Reverse (train outdoor, test indoor) ──────────────
    print("\nTEST 3: Reverse leave session out")
    print("  Train: Phase3 (outdoor)")
    print("  Test:  Phase1 + Phase2 (indoor — never seen)")
    print("-"*45)

    train_data3 = VODataset([
        'datasets/Phase3_Kochis.hdf5',
    ])
    test_data3 = VODataset([
        'datasets/Phase1_Kochis.hdf5',
        'datasets/Phase2_Kochis.hdf5',
    ])

    train_loader3 = DataLoader(train_data3, batch_size=BATCH_SIZE,
                               shuffle=True,  num_workers=0)
    test_loader3  = DataLoader(test_data3,  batch_size=BATCH_SIZE,
                               shuffle=False, num_workers=0)

    model3 = ImageOnlyModel().to(DEVICE)
    print("Training...")
    train_model(model3, train_loader3)
    mae3, r2_3, preds3, labels3 = evaluate(model3, test_loader3)
    print(f"Result: MAE={mae3:.4f}  R²={r2_3:.4f}")

    # ── Summary ───────────────────────────────────────────────────
    print(f"\n{'='*55}")
    print("GENERALISATION RESULTS SUMMARY")
    print(f"{'='*55}")
    print(f"{'Test':35s}  {'MAE':>7}  {'R²':>7}")
    print(f"{'-'*55}")
    print(f"{'Random split (mixed sessions)':35s}  "
          f"{mae1:.4f}   {r2_1:.4f}")
    print(f"{'Indoor→Outdoor (unseen env)':35s}  "
          f"{mae2:.4f}   {r2_2:.4f}")
    print(f"{'Outdoor→Indoor (unseen env)':35s}  "
          f"{mae3:.4f}   {r2_3:.4f}")
    print(f"{'Linear baseline (reference)':35s}  "
          f"{'0.1720':>7}   {'0.5060':>7}")
    print(f"\nGeneralisation gap (random→indoor→outdoor): "
          f"{r2_1 - r2_2:+.4f}")
    print(f"Generalisation gap (random→outdoor→indoor): "
          f"{r2_1 - r2_3:+.4f}")

    # ── Save results ──────────────────────────────────────────────
    with open('results/generalisation_results.txt', 'w') as f:
        f.write("GENERALISATION TEST RESULTS\n")
        f.write("="*55 + "\n")
        f.write(f"Random split:       MAE={mae1:.4f}  R²={r2_1:.4f}\n")
        f.write(f"Indoor to Outdoor:  MAE={mae2:.4f}  R2={r2_2:.4f}\n")
        f.write(f"Outdoor to Indoor:  MAE={mae3:.4f}  R2={r2_3:.4f}\n")
        f.write(f"Generalisation gap (indoor to outdoor): {r2_1 - r2_2:+.4f}\n")
        f.write(f"Generalisation gap (outdoor to indoor): {r2_1 - r2_3:+.4f}\n")

    # ── Figures ───────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    configs = [
        (preds1, labels1, mae1, r2_1,
         'Test 1: Random Split\n(mixed environments)',    'steelblue'),
        (preds2, labels2, mae2, r2_2,
         'Test 2: Indoor → Outdoor\n(unseen environment)','darkorange'),
        (preds3, labels3, mae3, r2_3,
         'Test 3: Outdoor → Indoor\n(unseen environment)','green'),
    ]
    for ax, (preds, labels, mae, r2, title, color) in zip(axes, configs):
        ax.scatter(labels, preds, s=1, alpha=0.3, color=color)
        ax.plot([0, 1], [0, 1], 'r--', label='perfect')
        ax.set_xlabel('actual uncertainty')
        ax.set_ylabel('predicted uncertainty')
        ax.set_title(f'{title}\nMAE={mae:.3f}  R²={r2:.3f}')
        ax.legend(fontsize=8)

    plt.suptitle('Generalisation Tests: Does the model work on unseen environments?',
                 fontsize=12)
    plt.tight_layout()
    plt.savefig('figures/generalisation_tests.png', dpi=150)
    print("\nFigure saved to figures/generalisation_tests.png")

    # ── Bar chart ─────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    test_names  = ['Random\nSplit', 'Indoor→\nOutdoor', 'Outdoor→\nIndoor',
                   'Linear\nBaseline']
    test_maes   = [mae1, mae2, mae3, 0.172]
    test_r2s    = [r2_1, r2_2, r2_3, 0.506]
    bar_colors  = ['steelblue', 'darkorange', 'green', 'grey']

    axes[0].bar(test_names, test_maes, color=bar_colors)
    axes[0].set_ylabel('MAE (lower is better)')
    axes[0].set_title('Mean Absolute Error')

    axes[1].bar(test_names, test_r2s, color=bar_colors)
    axes[1].set_ylabel('R² (higher is better)')
    axes[1].set_title('R² Score')
    axes[1].set_ylim(0, 1)

    plt.suptitle('Generalisation Summary', fontsize=12)
    plt.tight_layout()
    plt.savefig('figures/generalisation_summary.png', dpi=150)
    print("Figure saved to figures/generalisation_summary.png")
    print("\nResults saved to results/generalisation_results.txt")
    print("\nDone.")


if __name__ == '__main__':
    main()