"""
04_pretrained_generalisation.py
--------------------------------
Tests whether pretrained visual features generalise better than
features learned from scratch on a small dataset.

Architecture:
  - MobileNetV2 backbone pretrained on ImageNet (1.2M images)
  - Feature extractor frozen for first 10 epochs, then unfrozen
  - Combined with servo/velocity numbers via fusion head
  - Single uncertainty output

Train: Phase1 + Phase2 (indoor)
Test:  Phase3 (outdoor - never seen during training)

Compare results against 03_generalisation_test.py:
  From scratch indoor->outdoor: R2=-1.0833  MAE=0.2391
  From scratch random split:    R2=0.9807   MAE=0.0253  (script 02)
  Linear baseline:              R2=0.5060   MAE=0.1720
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import models, transforms
from sklearn.metrics import mean_absolute_error, r2_score
import os
import time

os.makedirs('results', exist_ok=True)
os.makedirs('figures', exist_ok=True)

DEVICE         = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH_SIZE     = 64
EPOCHS         = 30
LR_HEAD        = 1e-3
LR_BACKBONE    = 1e-5
UNFREEZE_EPOCH = 10
SEED           = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0)})")


# ── Dataset ───────────────────────────────────────────────────────

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

imagenet_transform = transforms.Compose([
    transforms.Resize((128, 160)),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


class VODataset(Dataset):
    def __init__(self, paths, augment=False):
        images_list, numbers_list, labels_list = [], [], []
        for path in paths:
            with h5py.File(path, 'r') as f:
                images_list.append(f['images'][:])
                numbers_list.append(np.concatenate(
                    [f['servos'][:], f['twists'][:]], axis=1))
                labels_list.append(f['labels'][:])

        self.images  = np.concatenate(images_list,  axis=0)
        self.numbers = np.concatenate(numbers_list, axis=0)
        self.labels  = np.concatenate(labels_list,  axis=0)
        self.augment = augment
        print(f"  Loaded {len(self.labels):,} samples "
              f"from {len(paths)} file(s)")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = torch.from_numpy(
            self.images[idx].astype(np.float32) / 255.0
        ).permute(2, 0, 1)

        if self.augment:
            if torch.rand(1) > 0.5:
                img = torch.flip(img, dims=[2])
            brightness = 0.8 + torch.rand(1).item() * 0.4
            img = torch.clamp(img * brightness, 0, 1)

        img   = imagenet_transform(img)
        num   = torch.from_numpy(self.numbers[idx].astype(np.float32))
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return img, num, label


# ── Model ─────────────────────────────────────────────────────────

class PretrainedModel(nn.Module):
    def __init__(self):
        super().__init__()

        backbone = models.mobilenet_v2(
            weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        self.backbone = backbone.features
        self.pool     = nn.AdaptiveAvgPool2d(1)

        self.img_proj = nn.Sequential(
            nn.Linear(1280, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
        )

        self.num_branch = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
        )

        self.fusion = nn.Sequential(
            nn.Linear(128 + 32, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )

        self.freeze_backbone()

    def freeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = False
        print("  Backbone: FROZEN")

    def unfreeze_backbone(self):
        for i, layer in enumerate(self.backbone):
            if i >= 15:
                for param in layer.parameters():
                    param.requires_grad = True
        print("  Backbone: last 3 blocks UNFROZEN for fine-tuning")

    def forward(self, img, num):
        feat     = self.backbone(img)
        feat     = self.pool(feat)
        feat     = feat.view(feat.size(0), -1)
        img_feat = self.img_proj(feat)
        num_feat = self.num_branch(num)
        combined = torch.cat([img_feat, num_feat], dim=1)
        return self.fusion(combined).squeeze(1)


# ── Training helpers ──────────────────────────────────────────────

def get_optimiser(model, phase='frozen'):
    if phase == 'frozen':
        params = [p for p in model.parameters() if p.requires_grad]
        return torch.optim.Adam(params, lr=LR_HEAD)
    else:
        return torch.optim.Adam([
            {'params': model.img_proj.parameters(),   'lr': LR_HEAD},
            {'params': model.num_branch.parameters(), 'lr': LR_HEAD},
            {'params': model.fusion.parameters(),     'lr': LR_HEAD},
            {'params': [p for p in model.backbone.parameters()
                        if p.requires_grad],          'lr': LR_BACKBONE},
        ])


def train_epoch(model, loader, optimiser, criterion):
    model.train()
    total_loss = 0
    for img, num, label in loader:
        img, num, label = (img.to(DEVICE), num.to(DEVICE),
                           label.to(DEVICE))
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
            pred = model(img.to(DEVICE),
                         num.to(DEVICE)).cpu().numpy()
            all_preds.append(pred)
            all_labels.append(label.numpy())
    preds  = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    return (mean_absolute_error(labels, preds),
            r2_score(labels, preds),
            preds, labels)


# ── Main ──────────────────────────────────────────────────────────

def main():

    # ── Load data ─────────────────────────────────────────────────
    print("\nLoading data...")
    print("Train (Phase1 + Phase2 indoor):")
    train_full = VODataset([
        'datasets/Phase1_Kochis.hdf5',
        'datasets/Phase2_Kochis.hdf5',
    ], augment=True)

    n       = len(train_full)
    n_train = int(0.85 * n)
    n_val   = n - n_train
    train_ds, val_ds = random_split(
        train_full, [n_train, n_val],
        generator=torch.Generator().manual_seed(SEED))
    print(f"  Train: {n_train}  Val: {n_val}")

    print("Test (Phase3 outdoor - unseen):")
    test_ds = VODataset([
        'datasets/Phase3_Kochis.hdf5',
    ], augment=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                              shuffle=True,  num_workers=0,
                              pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=0,
                              pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=0,
                              pin_memory=True)

    # ── Build model ───────────────────────────────────────────────
    print("\nBuilding pretrained model...")
    model     = PretrainedModel().to(DEVICE)
    trainable = sum(p.numel() for p in model.parameters()
                    if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters:     {total:,}")
    print(f"  Trainable parameters: {trainable:,}")
    print(f"  Frozen parameters:    {total - trainable:,}")

    criterion = nn.MSELoss()
    optimiser = get_optimiser(model, phase='frozen')
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, patience=3, factor=0.5)

    # ── Training loop ─────────────────────────────────────────────
    print(f"\nTraining for {EPOCHS} epochs...")
    print(f"  Epochs 1-{UNFREEZE_EPOCH}: "
          f"backbone frozen, training head only")
    print(f"  Epochs {UNFREEZE_EPOCH+1}-{EPOCHS}: "
          f"backbone partially unfrozen (fine-tuning)")

    train_losses, val_maes = [], []
    best_val_mae = float('inf')
    best_state   = None
    t0 = time.time()

    for epoch in range(EPOCHS):

        if epoch == UNFREEZE_EPOCH:
            model.unfreeze_backbone()
            optimiser = get_optimiser(model, phase='unfrozen')
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimiser, patience=3, factor=0.5)
            print(f"\n  [Epoch {epoch+1}] Switching to fine-tuning mode")
            trainable = sum(p.numel() for p in model.parameters()
                            if p.requires_grad)
            print(f"  Trainable parameters now: {trainable:,}")

        train_loss = train_epoch(model, train_loader,
                                 optimiser, criterion)
        val_mae, val_r2, _, _ = evaluate(model, val_loader)
        scheduler.step(val_mae)

        train_losses.append(train_loss)
        val_maes.append(val_mae)

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_state   = {k: v.clone()
                            for k, v in model.state_dict().items()}

        if (epoch + 1) % 5 == 0:
            elapsed = time.time() - t0
            phase   = ('frozen' if epoch < UNFREEZE_EPOCH
                       else 'finetune')
            print(f"  Epoch {epoch+1:2d}/{EPOCHS} [{phase}]  "
                  f"loss={train_loss:.4f}  "
                  f"val_MAE={val_mae:.4f}  "
                  f"val_R2={val_r2:.3f}  "
                  f"({elapsed:.0f}s)")

    model.load_state_dict(best_state)
    torch.save(best_state, 'results/pretrained_best.pt')
    print(f"\n  Best val MAE: {best_val_mae:.4f}")

    # ── Test set evaluation ───────────────────────────────────────
    print("\nEvaluating on Phase3 (outdoor - never seen)...")
    test_mae, test_r2, preds, labels = evaluate(model, test_loader)

    # ── Results summary ───────────────────────────────────────────
    scratch_indoor_outdoor_mae = 0.2391
    scratch_indoor_outdoor_r2  = -1.0833
    scratch_random_mae         = 0.0253
    scratch_random_r2          = 0.9807
    linear_mae                 = 0.1720
    linear_r2                  = 0.5060

    improvement_vs_scratch = test_r2 - scratch_indoor_outdoor_r2
    improvement_vs_linear  = test_r2 - linear_r2

    print(f"\n{'='*60}")
    print("RESULTS SUMMARY")
    print(f"{'='*60}")
    print(f"{'Model':38s}  {'MAE':>7}  {'R2':>7}")
    print(f"{'-'*60}")
    print(f"{'Pretrained (indoor->outdoor)':38s}  "
          f"{test_mae:.4f}   {test_r2:.4f}  <-- NEW")
    print(f"{'From scratch (indoor->outdoor)':38s}  "
          f"{scratch_indoor_outdoor_mae:.4f}   "
          f"{scratch_indoor_outdoor_r2:.4f}")
    print(f"{'From scratch (random split, script 02)':38s}  "
          f"{scratch_random_mae:.4f}   {scratch_random_r2:.4f}")
    print(f"{'Linear baseline':38s}  "
          f"{linear_mae:.4f}   {linear_r2:.4f}")
    print(f"\nImprovement vs from-scratch cross-env: "
          f"{improvement_vs_scratch:+.4f} R2 points")
    print(f"Improvement vs linear baseline:        "
          f"{improvement_vs_linear:+.4f} R2 points")

    if test_r2 > 0:
        print("\nPositive R2 achieved -- "
              "model generalises to unseen environment.")
    elif test_r2 > scratch_indoor_outdoor_r2:
        print("\nR2 improved over from-scratch but still negative -- "
              "partial generalisation. More diverse data needed.")
    else:
        print("\nNo improvement over from-scratch -- "
              "problem requires more diverse training environments.")

    # ── Save results ──────────────────────────────────────────────
    with open('results/pretrained_results.txt', 'w') as f:
        f.write("PRETRAINED MODEL RESULTS\n")
        f.write("="*60 + "\n")
        f.write("Train: Phase1 + Phase2 (indoor)\n")
        f.write("Test:  Phase3 (outdoor - never seen)\n\n")
        f.write(f"Pretrained indoor->outdoor:  "
                f"MAE={test_mae:.4f}  R2={test_r2:.4f}\n")
        f.write(f"From scratch indoor->outdoor: "
                f"MAE={scratch_indoor_outdoor_mae:.4f}  "
                f"R2={scratch_indoor_outdoor_r2:.4f}\n")
        f.write(f"From scratch random split:   "
                f"MAE={scratch_random_mae:.4f}  "
                f"R2={scratch_random_r2:.4f}\n")
        f.write(f"Linear baseline:             "
                f"MAE={linear_mae:.4f}  "
                f"R2={linear_r2:.4f}\n")
        f.write(f"\nImprovement vs from-scratch: "
                f"{improvement_vs_scratch:+.4f} R2 points\n")
        f.write(f"Improvement vs linear:       "
                f"{improvement_vs_linear:+.4f} R2 points\n")

    # ── Figures ───────────────────────────────────────────────────

    # Training curve
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(train_losses, label='train loss',
                 color='darkorange')
    axes[0].plot(val_maes, label='val MAE',
                 color='darkorange', linestyle='--')
    axes[0].axvline(UNFREEZE_EPOCH, color='red',
                    linestyle=':', linewidth=2,
                    label=f'unfreeze backbone (epoch {UNFREEZE_EPOCH})')
    axes[0].set_xlabel('epoch')
    axes[0].set_ylabel('loss / MAE')
    axes[0].set_title('Training Curve\n(trained on indoor only)')
    axes[0].legend()

    # Predicted vs actual
    axes[1].scatter(labels, preds, s=1, alpha=0.3,
                    color='darkorange')
    axes[1].plot([0, 1], [0, 1], 'r--', label='perfect')
    axes[1].set_xlabel('actual uncertainty')
    axes[1].set_ylabel('predicted uncertainty')
    axes[1].set_title(f'Indoor -> Outdoor Test\n'
                      f'MAE={test_mae:.3f}  R2={test_r2:.3f}')
    axes[1].legend()

    plt.suptitle('Pretrained MobileNetV2: Generalisation Test',
                 fontsize=13)
    plt.tight_layout()
    plt.savefig('figures/pretrained_generalisation.png', dpi=150)
    print("\nFigure saved to figures/pretrained_generalisation.png")

    # Comparison bar chart
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    model_names = [
        'Pretrained\n(indoor->outdoor)',
        'From scratch\n(indoor->outdoor)',
        'From scratch\n(random split)',
        'Linear\nbaseline',
    ]
    maes   = [test_mae,
              scratch_indoor_outdoor_mae,
              scratch_random_mae,
              linear_mae]
    r2s    = [test_r2,
              scratch_indoor_outdoor_r2,
              scratch_random_r2,
              linear_r2]
    colors = ['darkorange', 'steelblue', 'steelblue', 'grey']
    alphas = [1.0, 0.5, 1.0, 1.0]

    bars0 = axes[0].bar(model_names, maes, color=colors)
    for bar, alpha in zip(bars0, alphas):
        bar.set_alpha(alpha)
    axes[0].set_ylabel('MAE (lower is better)')
    axes[0].set_title('Mean Absolute Error')
    axes[0].axhline(linear_mae, color='grey', linestyle='--',
                    alpha=0.5, label='linear baseline')
    axes[0].legend(fontsize=8)
    axes[0].tick_params(axis='x', labelsize=8)

    bars1 = axes[1].bar(model_names, r2s, color=colors)
    for bar, alpha in zip(bars1, alphas):
        bar.set_alpha(alpha)
    axes[1].set_ylabel('R2 (higher is better)')
    axes[1].set_title('R2 Score')
    axes[1].axhline(0, color='black', linewidth=1)
    axes[1].axhline(linear_r2, color='grey', linestyle='--',
                    alpha=0.5, label='linear baseline')
    axes[1].legend(fontsize=8)
    axes[1].tick_params(axis='x', labelsize=8)

    plt.suptitle(
        'Model Comparison: Generalisation to Unseen Environments',
        fontsize=12)
    plt.tight_layout()
    plt.savefig('figures/pretrained_comparison.png', dpi=150)
    print("Figure saved to figures/pretrained_comparison.png")
    print("\nResults saved to results/pretrained_results.txt")
    print("\nDone.")


if __name__ == '__main__':
    main()