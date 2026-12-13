import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import time
import os

# =============================================================================
# CONFIGURATION
# =============================================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 128
EPOCHS = 3  # Mini-experiment: keep low for speed
LR = 0.001
DATA_ROOT = "./data"
SEED = 42

torch.manual_seed(SEED)
if DEVICE.type == "cuda":
    torch.cuda.manual_seed(SEED)

print(f"[Day 140] Device: {DEVICE}")
print(f"[Day 140] PyTorch Version: {torch.__version__}")

# =============================================================================
# DATA LOADING (CIFAR-10 - 32x32 RGB, suitable for all 3 architectures)
# =============================================================================
transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])

train_dataset = datasets.CIFAR10(root=DATA_ROOT, train=True, download=True, transform=transform_train)
test_dataset = datasets.CIFAR10(root=DATA_ROOT, train=False, download=True, transform=transform_test)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

CLASSES = 10

# =============================================================================
# ARCHITECTURE DEFINITIONS
# =============================================================================

# --- LeNet-5 (Adapted for 32x32 RGB CIFAR-10) ---
class LeNet5(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            # Input: 3x32x32
            nn.Conv2d(3, 6, kernel_size=5, stride=1, padding=0), # 6x28x28
            nn.ReLU(inplace=True),
            nn.AvgPool2d(kernel_size=2, stride=2),               # 6x14x14
            nn.Conv2d(6, 16, kernel_size=5, stride=1, padding=0),# 16x10x10
            nn.ReLU(inplace=True),
            nn.AvgPool2d(kernel_size=2, stride=2),               # 16x5x5
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120),
            nn.ReLU(inplace=True),
            nn.Linear(120, 84),
            nn.ReLU(inplace=True),
            nn.Linear(84, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# --- AlexNet (Adapted for 32x32 CIFAR-10) ---
# Original AlexNet expects 227x227. We adjust kernel/stride/padding for 32x32.
class AlexNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            # Input: 3x32x32
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1), # 64x32x32
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),                # 64x16x16
            
            nn.Conv2d(64, 192, kernel_size=3, padding=1),         # 192x16x16
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),                # 192x8x8
            
            nn.Conv2d(192, 384, kernel_size=3, padding=1),        # 384x8x8
            nn.ReLU(inplace=True),
            
            nn.Conv2d(384, 256, kernel_size=3, padding=1),        # 256x8x8
            nn.ReLU(inplace=True),
            
            nn.Conv2d(256, 256, kernel_size=3, padding=1),        # 256x8x8
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),                # 256x4x4
        )
        self.avgpool = nn.AdaptiveAvgPool2d((4, 4)) # Ensure 4x4 output
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256 * 4 * 4, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

# --- VGG (VGG11 configuration for CIFAR-10) ---
# Configuration: 8 conv layers + 3 FC layers
VGG11_CFG = [64, 'M', 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M']

class VGG(nn.Module):
    def __init__(self, cfg, num_classes=10, batch_norm=False):
        super().__init__()
        self.features = self._make_layers(cfg, batch_norm)
        # After 5 MaxPools on 32x32 -> 1x1. AdaptiveAvgPool handles variance.
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Linear(512, 4096),
            nn.ReLU(True),
            nn.Dropout(),
            nn.Linear(4096, 4096),
            nn.ReLU(True),
            nn.Dropout(),
            nn.Linear(4096, num_classes),
        )

    def _make_layers(self, cfg, batch_norm):
        layers = []
        in_channels = 3
        for v in cfg:
            if v == 'M':
                layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
            else:
                conv2d = nn.Conv2d(in_channels, v, kernel_size=3, padding=1)
                if batch_norm:
                    layers += [conv2d, nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
                else:
                    layers += [conv2d, nn.ReLU(inplace=True)]
                in_channels = v
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

def VGG11(num_classes=10):
    return VGG(VGG11_CFG, num_classes=num_classes, batch_norm=False)

# =============================================================================
# TRAINING / EVALUATION UTILITIES
# =============================================================================
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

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
    return running_loss / total, 100. * correct / total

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
    return running_loss / total, 100. * correct / total

# =============================================================================
# MAIN EXPERIMENT LOOP
# =============================================================================
MODELS = {
    "LeNet5": LeNet5(num_classes=CLASSES),
    "AlexNet": AlexNet(num_classes=CLASSES),
    "VGG11": VGG11(num_classes=CLASSES),
}

criterion = nn.CrossEntropyLoss()

results = {}

print("\n" + "="*60)
print("STARTING DAY 140 MINI-EXPERIMENT: CLASSIC ARCHITECTURES")
print("="*60)

for name, model in MODELS.items():
    print(f"\n--- {name} ---")
    model = model.to(DEVICE)
    params = count_parameters(model)
    print(f"Parameters: {params:,}")
    
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    
    start_time = time.time()
    best_acc = 0.0
    
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        test_loss, test_acc = evaluate(model, test_loader, criterion, DEVICE)
        scheduler.step()
        
        if test_acc > best_acc:
            best_acc = test_acc
            
        print(f"  Epoch {epoch:2d}/{EPOCHS} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
              f"Test Loss: {test_loss:.4f} Acc: {test_acc:.2f}%")
    
    elapsed = time.time() - start_time
    results[name] = {"params": params, "best_acc": best_acc, "time": elapsed}
    print(f"  Best Test Acc: {best_acc:.2f}% | Time: {elapsed:.1f}s")

# =============================================================================
# SUMMARY
# =============================================================================
print("\n" + "="*60)
print("EXPERIMENT SUMMARY (CIFAR-10, 3 Epochs)")
print("="*60)
print(f"{'Model':<10} | {'Params':>10} | {'Best Acc':>9} | {'Time (s)':>8}")
print("-" * 45)
for name, res in results.items():
    print(f"{name:<10} | {res['params']:>10,} | {res['best_acc']:>8.2f}% | {res['time']:>8.1f}")
print("="*60)
print("Note: Low epoch count for demo. LeNet5 is shallow for CIFAR10.")
print("AlexNet/VGG11 adapted for 32x32 input (reduced FC dims, adjusted pooling).")