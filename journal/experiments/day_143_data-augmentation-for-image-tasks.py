import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader, Subset
import numpy as np
import matplotlib.pyplot as plt
import random
import os

# Set seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ============================================================
# 1. Define Augmentation Pipelines
# ============================================================

# Basic normalization for CIFAR-10
normalize = transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))

# No augmentation (baseline)
transform_none = transforms.Compose([
    transforms.ToTensor(),
    normalize,
])

# Light augmentation
transform_light = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomCrop(32, padding=4),
    transforms.ToTensor(),
    normalize,
])

# Strong augmentation (AutoAugment-style)
transform_strong = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomCrop(32, padding=4),
    transforms.RandAugment(num_ops=2, magnitude=9),
    transforms.ToTensor(),
    transforms.RandomErasing(p=0.25, scale=(0.02, 0.33), ratio=(0.3, 3.3)),
    normalize,
])

# Test-time augmentation (TTA) - for inference
transform_tta = transforms.Compose([
    transforms.FiveCrop(28),
    transforms.Lambda(lambda crops: torch.stack([normalize(transforms.ToTensor()(crop)) for crop in crops])),
])

# ============================================================
# 2. Load CIFAR-10 Dataset
# ============================================================

data_root = "./data"
os.makedirs(data_root, exist_ok=True)

# Full training set
full_train_dataset = datasets.CIFAR10(root=data_root, train=True, download=True, transform=transform_none)
test_dataset = datasets.CIFAR10(root=data_root, train=False, download=True, transform=transform_none)

# Use subset for speed (5000 training samples)
train_indices = list(range(5000))
train_subset = Subset(full_train_dataset, train_indices)

# Create augmented versions of the same subset
class AugmentedSubset(torch.utils.data.Dataset):
    def __init__(self, base_dataset, transform):
        self.base_dataset = base_dataset
        self.transform = transform
    
    def __len__(self):
        return len(self.base_dataset)
    
    def __getitem__(self, idx):
        img, label = self.base_dataset[idx]
        # Convert tensor back to PIL for augmentation
        img_pil = transforms.ToPILImage()(img)
        img_aug = self.transform(img_pil)
        return img_aug, label

train_none = AugmentedSubset(train_subset, transform_none)
train_light = AugmentedSubset(train_subset, transform_light)
train_strong = AugmentedSubset(train_subset, transform_strong)

# DataLoaders
batch_size = 128
loader_none = DataLoader(train_none, batch_size=batch_size, shuffle=True, num_workers=2)
loader_light = DataLoader(train_light, batch_size=batch_size, shuffle=True, num_workers=2)
loader_strong = DataLoader(train_strong, batch_size=batch_size, shuffle=True, num_workers=2)
loader_test = DataLoader(test_dataset, batch_size=256, shuffle=False, num_workers=2)

classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

# ============================================================
# 3. Simple CNN Model
# ============================================================

class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.25),
            
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.25),
            
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.25),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes),
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# ============================================================
# 4. Training & Evaluation Functions
# ============================================================

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
    
    epoch_loss = running_loss / total
    epoch_acc = 100. * correct / total
    return epoch_loss, epoch_acc

def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    
    epoch_loss = running_loss / total
    epoch_acc = 100. * correct / total
    return epoch_loss, epoch_acc

def train_model(name, train_loader, test_loader, epochs=10, lr=0.001):
    print(f"\n{'='*50}")
    print(f"Training: {name}")
    print(f"{'='*50}")
    
    model = SimpleCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    history = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}
    best_acc = 0.0
    
    for epoch in range(epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        scheduler.step()
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)
        
        if test_acc > best_acc:
            best_acc = test_acc
        
        print(f"Epoch {epoch+1:2d}/{epochs} | "
              f"Train: {train_loss:.4f} ({train_acc:.2f}%) | "
              f"Test: {test_loss:.4f} ({test_acc:.2f}%) | "
              f"LR: {optimizer.param_groups[0]['lr']:.6f}")
    
    print(f"Best Test Accuracy: {best_acc:.2f}%")
    return model, history, best_acc

# ============================================================
# 5. Visualization Functions
# ============================================================

def denormalize(tensor, mean=(0.4914, 0.4822, 0.4465), std=(0.2470, 0.2435, 0.2616)):
    """Denormalize tensor for visualization."""
    mean = torch.tensor(mean).view(3, 1, 1)
    std = torch.tensor(std).view(3, 1, 1)
    return tensor * std + mean

def show_augmentation_examples():
    """Display original vs augmented images."""
    # Get a batch from the base dataset (no transform)
    base_loader = DataLoader(train_subset, batch_size=8, shuffle=True)
    images, labels = next(iter(base_loader))
    
    fig, axes = plt.subplots(4, 8, figsize=(16, 8))
    fig.suptitle('Data Augmentation Examples (CIFAR-10)', fontsize=16)
    
    transform_names = ['Original', 'Light Aug', 'Strong Aug', 'Strong Aug (2nd)']
    transforms_list = [transform_none, transform_light, transform_strong, transform_strong]
    
    for row_idx, (name, tf) in enumerate(zip(transform_names, transforms_list)):
        for col_idx in range(8):
            img_pil = transforms.ToPILImage()(images[col_idx])
            img_aug = tf(img_pil)
            img_vis = denormalize(img_aug).clamp(0, 1).permute(1, 2, 0).numpy()
            
            ax = axes[row_idx, col_idx]
            ax.imshow(img_vis)
            ax.set_title(f"{name}\n{classes[labels[col_idx]]}", fontsize=8)
            ax.axis('off')
    
    plt.tight_layout()
    plt.savefig('augmentation_examples.png', dpi=150, bbox_inches='tight')
    print("\nSaved augmentation_examples.png")
    plt.close()

def plot_training_curves(histories, names):
    """Plot training curves for comparison."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Training Comparison: Data Augmentation Strategies', fontsize=14)
    
    colors = ['tab:blue', 'tab:orange', 'tab:green']
    
    for idx, (history, name, color) in enumerate(zip(histories, names, colors)):
        epochs = range(1, len(history['train_acc']) + 1)
        
        axes[0, 0].plot(epochs, history['train_acc'], label=name, color=color, linestyle='--', alpha=0.7)
        axes[0, 1].plot(epochs, history['test_acc'], label=name, color=color)
        axes[1, 0].plot(epochs, history['train_loss'], label=name, color=color, linestyle='--', alpha=0.7)
        axes[1, 1].plot(epochs, history['test_loss'], label=name, color=color)
    
    axes[0, 0].set_title('Training Accuracy')
    axes[0, 1].set_title('Test Accuracy')
    axes[1, 0].set_title('Training Loss')
    axes[1, 1].set_title('Test Loss')
    
    for ax in axes.flat:
        ax.set_xlabel('Epoch')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_comparison.png', dpi=150, bbox_inches='tight')
    print("Saved training_comparison.png")
    plt.close()

# ============================================================
# 6. Test-Time Augmentation (TTA) Evaluation
# ============================================================

def evaluate_tta(model, test_dataset, device, n_crops=5):
    """Evaluate with Test-Time Augmentation (FiveCrop)."""
    model.eval()
    correct = 0
    total = 0
    
    # Create TTA loader
    tta_dataset = datasets.CIFAR10(root=data_root, train=False, download=False, transform=transform_tta)
    tta_loader = DataLoader(tta_dataset, batch_size=64, shuffle=False, num_workers=2)
    
    with torch.no_grad():
        for inputs, targets in tta_loader:
            # inputs shape: (batch, n_crops, C, H, W)
            bs, nc, c, h, w = inputs.shape
            inputs = inputs.view(-1, c, h, w).to(device)
            targets = targets.to(device)
            
            outputs = model(inputs)
            outputs = outputs.view(bs, nc, -1).mean(dim=1)  # Average predictions
            _, predicted = outputs.max(1)
            
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    
    return 100. * correct / total

# ============================================================
# 7. Main Experiment
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Day 143: Data Augmentation for Image Tasks")
    print("=" * 60)
    
    # Show augmentation examples
    show_augmentation_examples()
    
    # Train with different augmentation strategies
    epochs = 15
    
    print("\n[1/3] Training with NO augmentation...")
    model_none, hist_none, acc_none = train_model("No Augmentation", loader_none, loader_test, epochs=epochs)
    
    print("\n[2/3] Training with LIGHT augmentation...")
    model_light, hist_light, acc_light = train_model("Light Augmentation", loader_light, loader_test, epochs=epochs)
    
    print("\n[3/3] Training with STRONG augmentation...")
    model_strong, hist_strong, acc_strong = train_model("Strong Augmentation", loader_strong, loader_test, epochs=epochs)
    
    # Plot comparison
    plot_training_curves([hist_none, hist_light, hist_strong], 
                         ['No Aug', 'Light Aug', 'Strong Aug'])
    
    # TTA evaluation on best model
    print("\n" + "=" * 50)
    print("Test-Time Augmentation (TTA) Evaluation")
    print("=" * 50)
    
    tta_acc_none = evaluate_tta(model_none, test_dataset, device)
    tta_acc_light = evaluate_tta(model_light, test_dataset, device)
    tta_acc_strong = evaluate_tta(model_strong, test_dataset, device)
    
    print(f"No Aug + TTA:     {tta_acc_none:.2f}% (base: {acc_none:.2f}%)")
    print(f"Light Aug + TTA:  {tta_acc_light:.2f}% (base: {acc_light:.2f}%)")
    print(f"Strong Aug + TTA: {tta_acc_strong:.2f}% (base: {acc_strong:.2f}%)")
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"{'Strategy':<20} {'Test Acc':>10} {'Test Acc + TTA':>15} {'Improvement':>12}")
    print("-" * 60)
    print(f"{'No Augmentation':<20} {acc_none:>9.2f}% {tta_acc_none:>14.2f}% {tta_acc_none-acc_none:>11.2f}%")
    print(f"{'Light Augmentation':<20} {acc_light:>9.2f}% {tta_acc_light:>14.2f}% {tta_acc_light-acc_light:>11.2f}%")
    print(f"{'Strong Augmentation':<20} {acc_strong:>9.2f}% {tta_acc_strong:>14.2f}% {tta_acc_strong-acc_strong:>11.2f}%")
    print("=" * 60)
    
    # Key takeaways
    print("\nKEY TAKEAWAYS:")
    print("1. Data augmentation acts as regularization, reducing overfitting")
    print("2. Strong augmentation (RandAugment + Cutout) typically outperforms light")
    print("3. Test-Time Augmentation (TTA) provides free accuracy boost at inference")
    print("4. Augmentation effectiveness depends on dataset size and model capacity")
    print("5. For small datasets: stronger augmentation + TTA is crucial")