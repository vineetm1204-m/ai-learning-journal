import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import time
import copy
import os

# ─── Reproducibility ───
torch.manual_seed(142)
np.random.seed(142)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# ─── Config ───
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 64
NUM_WORKERS = 2
FEATURE_EXTRACT_EPOCHS = 3
FINE_TUNE_EPOCHS = 3
LR_HEAD = 1e-3
LR_FINE_TUNE = 1e-4
WEIGHT_DECAY = 1e-4
NUM_CLASSES = 10
DATA_ROOT = "./data_cifar10"

print(f"Device: {DEVICE}")

# ─── Data ───
# Pre-trained models expect 224x224, ImageNet normalization
train_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

test_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

full_train = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=True, transform=train_transform)
test_set = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=False, download=True, transform=test_transform)

# Use subset for speed (5000 train, 1000 val, 2000 test)
train_size = 5000
val_size = 1000
_, train_subset = random_split(full_train, [len(full_train) - train_size, train_size], generator=torch.Generator().manual_seed(142))
val_subset, _ = random_split(test_set, [val_size, len(test_set) - val_size], generator=torch.Generator().manual_seed(142))
test_subset, _ = random_split(test_set, [2000, len(test_set) - 2000], generator=torch.Generator().manual_seed(142))

train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
test_loader = DataLoader(test_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

print(f"Train: {len(train_subset)}, Val: {len(val_subset)}, Test: {len(test_subset)}")

# ─── Model Factory ───
def build_model(pretrained=True, freeze_backbone=False):
    model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False
    # Replace final FC
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, NUM_CLASSES)
    # New head always trainable
    for param in model.fc.parameters():
        param.requires_grad = True
    return model.to(DEVICE)

# ─── Training / Evaluation ───
def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * inputs.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(targets).sum().item()
        total += targets.size(0)
    return running_loss / total, correct / total

@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        running_loss += loss.item() * inputs.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(targets).sum().item()
        total += targets.size(0)
    return running_loss / total, correct / total

def run_training(model, train_loader, val_loader, epochs, lr, weight_decay, phase_name):
    criterion = nn.CrossEntropyLoss()
    # Only optimize params that require grad
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0
    best_state = None

    print(f"\n=== {phase_name} ===")
    print(f"Trainable params: {sum(p.numel() for p in params):,}")

    for epoch in range(1, epochs + 1):
        start = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc = evaluate(model, val_loader, criterion)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())

        print(f"Epoch {epoch:2d}/{epochs} | "
              f"Train: {tr_loss:.4f} / {tr_acc:.4f} | "
              f"Val: {val_loss:.4f} / {val_acc:.4f} | "
              f"LR: {optimizer.param_groups[0]['lr']:.2e} | "
              f"Time: {time.time()-start:.1f}s")

    # Load best
    if best_state:
        model.load_state_dict(best_state)
    return history, best_val_acc

# ─── Experiment ───
print("\n" + "="*60)
print("DAY 142: Transfer Learning & Fine-Tuning Mini-Experiment")
print("="*60)

# Phase 1: Feature Extraction (freeze backbone)
print("\n[Phase 1] Feature Extraction - Backbone Frozen")
model_fe = build_model(pretrained=True, freeze_backbone=True)
hist_fe, best_fe = run_training(model_fe, train_loader, val_loader,
                                 FEATURE_EXTRACT_EPOCHS, LR_HEAD, WEIGHT_DECAY,
                                 "Feature Extraction")

# Phase 2: Fine-Tuning (unfreeze all, lower LR)
print("\n[Phase 2] Fine-Tuning - Backbone Unfrozen")
for param in model_fe.parameters():
    param.requires_grad = True
hist_ft, best_ft = run_training(model_fe, train_loader, val_loader,
                                 FINE_TUNE_EPOCHS, LR_FINE_TUNE, WEIGHT_DECAY,
                                 "Fine-Tuning")

# Baseline: Train from scratch (no pretrained weights)
print("\n[Baseline] Training from Scratch (Random Init)")
model_scratch = build_model(pretrained=False, freeze_backbone=False)
hist_scratch, best_scratch = run_training(model_scratch, train_loader, val_loader,
                                           FEATURE_EXTRACT_EPOCHS + FINE_TUNE_EPOCHS, LR_HEAD, WEIGHT_DECAY,
                                           "From Scratch")

# Final Test Evaluation
print("\n" + "="*60)
print("FINAL TEST SET EVALUATION")
print("="*60)
criterion = nn.CrossEntropyLoss()

_, test_acc_fe = evaluate(model_fe, test_loader, criterion)
print(f"Transfer Learning (FE + FT) Test Acc: {test_acc_fe:.4f}")

_, test_acc_scratch = evaluate(model_scratch, test_loader, criterion)
print(f"From Scratch Test Acc:                {test_acc_scratch:.4f}")

# ─── Plotting ───
def plot_histories(hist_fe, hist_ft, hist_scratch, fe_epochs):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    epochs_fe = range(1, fe_epochs + 1)
    epochs_ft = range(fe_epochs + 1, fe_epochs + len(hist_ft["train_loss"]) + 1)
    epochs_scratch = range(1, len(hist_scratch["train_loss"]) + 1)

    # Loss
    axes[0,0].plot(epochs_fe, hist_fe["train_loss"], 'b-', label='FE Train')
    axes[0,0].plot(epochs_fe, hist_fe["val_loss"], 'b--', label='FE Val')
    axes[0,0].plot(epochs_ft, hist_ft["train_loss"], 'r-', label='FT Train')
    axes[0,0].plot(epochs_ft, hist_ft["val_loss"], 'r--', label='FT Val')
    axes[0,0].plot(epochs_scratch, hist_scratch["train_loss"], 'g-', label='Scratch Train')
    axes[0,0].plot(epochs_scratch, hist_scratch["val_loss"], 'g--', label='Scratch Val')
    axes[0,0].axvline(fe_epochs + 0.5, color='k', linestyle=':', alpha=0.5)
    axes[0,0].set_title("Loss Curves")
    axes[0,0].set_xlabel("Epoch")
    axes[0,0].set_ylabel("CrossEntropy Loss")
    axes[0,0].legend(fontsize=8)
    axes[0,0].grid(True, alpha=0.3)

    # Accuracy
    axes[0,1].plot(epochs_fe, hist_fe["train_acc"], 'b-', label='FE Train')
    axes[0,1].plot(epochs_fe, hist_fe["val_acc"], 'b--', label='FE Val')
    axes[0,1].plot(epochs_ft, hist_ft["train_acc"], 'r-', label='FT Train')
    axes[0,1].plot(epochs_ft, hist_ft["val_acc"], 'r--', label='FT Val')
    axes[0,1].plot(epochs_scratch, hist_scratch["train_acc"], 'g-', label='Scratch Train')
    axes[0,1].plot(epochs_scratch, hist_scratch["val_acc"], 'g--', label='Scratch Val')
    axes[0,1].axvline(fe_epochs + 0.5, color='k', linestyle=':', alpha=0.5)
    axes[0,1].set_title("Accuracy Curves")
    axes[0,1].set_xlabel("Epoch")
    axes[0,1].set_ylabel("Accuracy")
    axes[0,1].legend(fontsize=8)
    axes[0,1].grid(True, alpha=0.3)

    # Bar chart: Best Val Acc
    methods = ['Feature\nExtraction', 'Fine-Tuned', 'From Scratch']
    best_vals = [max(hist_fe["val_acc"]), max(hist_ft["val_acc"]), max(hist_scratch["val_acc"])]
    colors = ['skyblue', 'lightcoral', 'lightgreen']
    axes[1,0].bar(methods, best_vals, color=colors, edgecolor='black')
    axes[1,0].set_ylim(0, 1.0)
    axes[1,0].set_ylabel("Best Val Accuracy")
    axes[1,0].set_title("Best Validation Accuracy")
    for i, v in enumerate(best_vals):
        axes[1,0].text(i, v + 0.01, f"{v:.3f}", ha='center', fontweight='bold')

    # Bar chart: Test Acc
    test_accs = [test_acc_fe, test_acc_fe, test_acc_scratch]  # FE and FT share same final model
    axes[1,1].bar(['Transfer\nLearning', 'From Scratch'], [test_acc_fe, test_acc_scratch], color=['gold', 'lightgreen'], edgecolor='black')
    axes[1,1].set_ylim(0, 1.0)
    axes[1,1].set_ylabel("Test Accuracy")
    axes[1,1].set_title("Final Test Accuracy")
    for i, v in enumerate([test_acc_fe, test_acc_scratch]):
        axes[1,1].text(i, v + 0.01, f"{v:.3f}", ha='center', fontweight='bold')

    plt.tight_layout()
    plt.savefig("day142_transfer_learning_results.png", dpi=150, bbox_inches='tight')
    print("\nPlot saved to day142_transfer_learning_results.png")
    plt.close()

plot_histories(hist_fe, hist_ft, hist_scratch, FEATURE_EXTRACT_EPOCHS)

# ─── Summary ───
print("\n" + "="*60)
print("SUMMARY")
print("="*60)
print(f"Feature Extraction (frozen backbone) best val acc: {max(hist_fe['val_acc']):.4f}")
print(f"Fine-Tuning (unfrozen, low LR) best val acc:       {max(hist_ft['val_acc']):.4f}")
print(f"From Scratch (random init) best val acc:           {max(hist_scratch['val_acc']):.4f}")
print(f"\nFinal Test Accuracy:")
print(f"  Transfer Learning (FE → FT): {test_acc_fe:.4f}")
print(f"  From Scratch:                {test_acc_scratch:.4f}")
print(f"  Improvement:                 {test_acc_fe - test_acc_scratch:+.4f}")
print("\nKey Takeaways:")
print("  1. Pre-trained features provide strong initialization")
print("  2. Feature extraction learns a good head quickly")
print("  3. Fine-tuning adapts features to target domain")
print("  4. Lower LR for fine-tuning prevents catastrophic forgetting")
print("  5. Transfer learning especially helps with limited data")
print("="*60)