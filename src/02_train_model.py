"""
02_train_model.py
-----------------
Multi-input CNN that predicts VO uncertainty from:
  - Image (120x160x3)
  - 4 numbers: pan, tilt, linear_vel, angular_vel

Trains three variants to compare:
  1. Numbers only  (should match linear baseline)
  2. Image only    (can it see what the linear model missed?)
  3. Combined      (the real model - should beat both)

Results saved to results/model_results.txt
Figures saved to figures/
"""

import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import os
import time

os.makedirs('results', exist_ok=True)
os.makedirs('figures', exist_ok=True)

DEVICE     = torch.device('cuda')
BATCH_SIZE = 128
EPOCHS     = 30
LR         = 1e-3
SEED       = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

print(f"Using device: {DEVICE} ({torch.cuda.get_device_name(0)})")

# ── Dataset ───────────────────────────────────────────────────────

class VODataset(Dataset):
    """Loads (image, numbers, label) tuples from HDF5 files."""

    def __init__(self, paths):
        images_list, numbers_list, labels_list = [], [], []

        for path in paths:
            with h5py.File(path, 'r') as f:
                imgs   = f['images'][:]       # (N, H, W, 3) uint8
                servos = f['servos'][:]        # (N, 2) float32
                twists = f['twists'][:]        # (N, 2) float32
                labels = f['labels'][:]        # (N,)   float32

            images_list.append(imgs)
            numbers_list.append(np.concatenate([servos, twists], axis=1))
            labels_list.append(labels)

        self.images  = np.concatenate(images_list,  axis=0)  # (N, H, W, 3)
        self.numbers = np.concatenate(numbers_list, axis=0)  # (N, 4)
        self.labels  = np.concatenate(labels_list,  axis=0)  # (N,)

        print(f"  Loaded {len(self.labels)} samples from {len(paths)} file(s)")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # Image: uint8 HWC → float32 CHW, normalised to [0, 1]
        img = self.images[idx].astype(np.float32) / 255.0
        img = torch.from_numpy(img).permute(2, 0, 1)  # (3, 120, 160)

        num   = torch.from_numpy(self.numbers[idx].astype(np.float32))
        label = torch.tensor(self.labels[idx], dtype=torch.float32)

        return img, num, label


# ── Model architectures ───────────────────────────────────────────

class NumbersOnlyModel(nn.Module):
    """Baseline: 4 numbers → uncertainty. Should match linear regression."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()   # output in [0, 1]
        )

    def forward(self, img, num):
        return self.net(num).squeeze(1)


class ImageOnlyModel(nn.Module):
    """Image only → uncertainty. No motion/position input."""

    def __init__(self):
        super().__init__()
        # Small CNN: 3 conv layers then a classifier head
        self.cnn = nn.Sequential(
            # Block 1: 3x160x120 → 16x80x60
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 2: 16x80x60 → 32x40x30
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 3: 32x40x30 → 64x20x15
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 4: 64x20x15 → 64x10x7
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        # 64 * 10 * 7 = 4480
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(4480, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, img, num):
        return self.head(self.cnn(img)).squeeze(1)


class CombinedModel(nn.Module):
    """Image + numbers → uncertainty. The real model."""

    def __init__(self):
        super().__init__()
        # Same CNN as above
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.cnn_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(4480, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
        )
        # Numbers branch
        self.num_head = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
        )
        # Fusion: 128 (image) + 32 (numbers) → 1
        self.fusion = nn.Sequential(
            nn.Linear(128 + 32, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, img, num):
        img_feat = self.cnn_head(self.cnn(img))
        num_feat = self.num_head(num)
        combined = torch.cat([img_feat, num_feat], dim=1)
        return self.fusion(combined).squeeze(1)


# ── Training and evaluation functions ────────────────────────────

def train_epoch(model, loader, optimiser, criterion):
    model.train()
    total_loss = 0
    for img, num, label in loader:
        img, num, label = img.to(DEVICE), num.to(DEVICE), label.to(DEVICE)
        optimiser.zero_grad()
        pred = model(img, num)
        loss = criterion(pred, label)
        loss.backward()
        optimiser.step()
        total_loss += loss.item() * len(label)
    return total_loss / len(loader.dataset)


def evaluate(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for img, num, label in loader:
            img, num = img.to(DEVICE), num.to(DEVICE)
            pred = model(img, num).cpu().numpy()
            all_preds.append(pred)
            all_labels.append(label.numpy())
    preds  = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    return (mean_absolute_error(labels, preds),
            r2_score(labels, preds),
            preds, labels)


def train_model(name, model, train_loader, val_loader):
    print(f"\n{'='*50}")
    print(f"Training: {name}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    model = model.to(DEVICE)
    optimiser = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, patience=3, factor=0.5, verbose=False)
    criterion = nn.MSELoss()

    train_losses, val_maes = [], []
    best_mae  = float('inf')
    best_state = None
    t0 = time.time()

    for epoch in range(EPOCHS):
        train_loss = train_epoch(model, train_loader, optimiser, criterion)
        val_mae, val_r2, _, _ = evaluate(model, val_loader)
        scheduler.step(val_mae)
        train_losses.append(train_loss)
        val_maes.append(val_mae)

        if val_mae < best_mae:
            best_mae   = val_mae
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % 5 == 0:
            elapsed = time.time() - t0
            print(f"  Epoch {epoch+1:2d}/{EPOCHS}  "
                  f"loss={train_loss:.4f}  "
                  f"val_MAE={val_mae:.4f}  "
                  f"val_R²={val_r2:.3f}  "
                  f"({elapsed:.0f}s)")

    # Restore best weights
    model.load_state_dict(best_state)
    torch.save(best_state, f'results/{name.replace(" ", "_")}_best.pt')
    print(f"  Best val MAE: {best_mae:.4f}")
    return model, train_losses, val_maes


# ── Main ──────────────────────────────────────────────────────────

def main():
    # Load data
    print("\nLoading data...")
    all_paths = [
        'datasets/Phase1_Kochis.hdf5',
        'datasets/Phase2_Kochis.hdf5',
        'datasets/Phase3_Kochis.hdf5',
    ]
    dataset = VODataset(all_paths)

    # Split: 70% train, 15% val, 15% test
    n       = len(dataset)
    n_train = int(0.70 * n)
    n_val   = int(0.15 * n)
    n_test  = n - n_train - n_val

    train_ds, val_ds, test_ds = random_split(
        dataset, [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(SEED))

    print(f"  Train: {n_train}  Val: {n_val}  Test: {n_test}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                              shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=0)

    # Train all three variants
    models_to_train = [
        ('Numbers Only', NumbersOnlyModel()),
        ('Image Only',   ImageOnlyModel()),
        ('Combined',     CombinedModel()),
    ]

    results  = {}
    all_loss = {}

    for name, model in models_to_train:
        model, train_losses, val_maes = train_model(
            name, model, train_loader, val_loader)
        test_mae, test_r2, preds, labels = evaluate(model, test_loader)
        results[name]  = (test_mae, test_r2, preds, labels)
        all_loss[name] = (train_losses, val_maes)
        print(f"  TEST  MAE={test_mae:.4f}  R²={test_r2:.4f}")

    # ── Print summary ─────────────────────────────────────────────
    print(f"\n{'='*50}")
    print("FINAL RESULTS (test set)")
    print(f"{'='*50}")
    print(f"{'Model':20s}  {'MAE':>8}  {'R²':>8}  vs baseline")
    print(f"{'-'*50}")
    baseline_mae = 0.172
    baseline_r2  = 0.506
    for name, (mae, r2, _, _) in results.items():
        mae_diff = mae - baseline_mae
        r2_diff  = r2  - baseline_r2
        print(f"{name:20s}  {mae:.4f}    {r2:.4f}   "
              f"MAE {mae_diff:+.4f}  R² {r2_diff:+.4f}")
    print(f"{'Linear baseline':20s}  {baseline_mae:.4f}    "
          f"{baseline_r2:.4f}   (reference)")

    # ── Save results ──────────────────────────────────────────────
    with open('results/model_results.txt', 'w') as f:
        f.write("MODEL RESULTS\n")
        f.write("="*50 + "\n")
        f.write(f"{'Model':20s}  {'MAE':>8}  {'R²':>8}\n")
        for name, (mae, r2, _, _) in results.items():
            f.write(f"{name:20s}  {mae:.4f}    {r2:.4f}\n")
        f.write(f"{'Linear baseline':20s}  {baseline_mae:.4f}    "
                f"{baseline_r2:.4f}\n")

    # ── Figures ───────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    colors = {'Numbers Only': 'steelblue',
              'Image Only':   'darkorange',
              'Combined':     'green'}

    # Row 1: predicted vs actual for each model
    for col, (name, (mae, r2, preds, labels)) in enumerate(results.items()):
        ax = axes[0, col]
        ax.scatter(labels, preds, s=1, alpha=0.3, color=colors[name])
        ax.plot([0, 1], [0, 1], 'r--', label='perfect')
        ax.set_xlabel('actual uncertainty')
        ax.set_ylabel('predicted uncertainty')
        ax.set_title(f'{name}\nMAE={mae:.3f}  R²={r2:.3f}')
        ax.legend(fontsize=8)

    # Row 2: training curves
    for col, (name, (train_losses, val_maes)) in enumerate(all_loss.items()):
        ax = axes[1, col]
        ax.plot(train_losses, label='train loss', color=colors[name])
        ax.plot(val_maes,     label='val MAE',
                color=colors[name], linestyle='--')
        ax.set_xlabel('epoch')
        ax.set_ylabel('loss / MAE')
        ax.set_title(f'{name}: training curve')
        ax.legend(fontsize=8)

    plt.suptitle('Model Comparison: Numbers Only vs Image Only vs Combined',
                 fontsize=13)
    plt.tight_layout()
    plt.savefig('figures/model_comparison.png', dpi=150)
    plt.show()

    # Bar chart summary
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    names = list(results.keys()) + ['Linear baseline']
    maes  = [results[n][0] for n in results] + [baseline_mae]
    r2s   = [results[n][1] for n in results] + [baseline_r2]
    bar_colors = ['steelblue', 'darkorange', 'green', 'grey']

    axes[0].bar(names, maes, color=bar_colors)
    axes[0].set_ylabel('MAE (lower is better)')
    axes[0].set_title('Mean Absolute Error')
    axes[0].axhline(baseline_mae, color='grey',
                    linestyle='--', label='baseline')

    axes[1].bar(names, r2s, color=bar_colors)
    axes[1].set_ylabel('R² (higher is better)')
    axes[1].set_title('R² Score')
    axes[1].axhline(baseline_r2, color='grey',
                    linestyle='--', label='baseline')
    axes[1].set_ylim(0, 1)

    for ax in axes:
        ax.tick_params(axis='x', rotation=15)
        ax.legend()

    plt.suptitle('Model Comparison vs Linear Baseline', fontsize=13)
    plt.tight_layout()
    plt.savefig('figures/model_summary.png', dpi=150)
    plt.show()

    print("\nResults saved to results/model_results.txt")
    print("Figures saved to figures/")
    print("\nDone.")


if __name__ == '__main__':
    main()