import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import os
import time

# --- Configuration ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 128
EPOCHS = 10
LR = 0.01
MOMENTUM = 0.9
SEED = 42
HIDDEN_LAYERS = [512, 256, 128] # Deep enough to show initialization effects
INPUT_DIM = 28 * 28
OUTPUT_DIM = 10
DATA_ROOT = './data'

torch.manual_seed(SEED)
np.random.seed(SEED)
if DEVICE.type == 'cuda':
    torch.cuda.manual_seed_all(SEED)

# --- Data Loading ---
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_dataset = datasets.MNIST(root=DATA_ROOT, train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root=DATA_ROOT, train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

# --- Model Definition ---
class DeepMLP(nn.Module):
    def __init__(self, input_dim, hidden_layers, output_dim, init_fn=None):
        super().__init__()
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_layers:
            linear = nn.Linear(prev_dim, hidden_dim)
            if init_fn:
                init_fn(linear)
            layers.append(linear)
            layers.append(nn.ReLU(inplace=True))
            prev_dim = hidden_dim
            
        self.feature_extractor = nn.Sequential(*layers)
        self.classifier = nn.Linear(prev_dim, output_dim)
        if init_fn:
            init_fn(self.classifier)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.feature_extractor(x)
        x = self.classifier(x)
        return x

# --- Initialization Strategies ---
def init_xavier_uniform(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)

def init_he_normal(m):
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
        if m.bias is not None:
            nn.init.zeros_(m.bias)

def init_random_normal(m, std=0.01):
    if isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, mean=0.0, std=std)
        if m.bias is not None:
            nn.init.zeros_(m.bias)

# --- Training & Evaluation ---
def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for data, target in loader:
        data, target = data.to(DEVICE), target.to(DEVICE)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * data.size(0)
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()
    return running_loss / total, 100. * correct / total

def evaluate(model, loader, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(DEVICE), target.to(DEVICE)
            output = model(data)
            loss = criterion(output, target)
            running_loss += loss.item() * data.size(0)
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
    return running_loss / total, 100. * correct / total

# --- Experiment Runner ---
def run_experiment(name, init_fn, color):
    print(f"\n{'='*20} Running: {name} {'='*20}")
    model = DeepMLP(INPUT_DIM, HIDDEN_LAYERS, OUTPUT_DIM, init_fn=init_fn).to(DEVICE)
    optimizer = optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM)
    criterion = nn.CrossEntropyLoss()
    
    history = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}
    
    start_time = time.time()
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion)
        test_loss, test_acc = evaluate(model, test_loader, criterion)
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)
        
        print(f"Epoch {epoch:2d}/{EPOCHS} | Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | Test Loss: {test_loss:.4f} Acc: {test_acc:.2f}%")
        
    elapsed = time.time() - start_time
    print(f"Finished {name} in {elapsed:.2f}s. Best Test Acc: {max(history['test_acc']):.2f}%")
    return history, color

# --- Main Execution ---
if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    print(f"Architecture: MLP {INPUT_DIM} -> {' -> '.join(map(str, HIDDEN_LAYERS))} -> {OUTPUT_DIM}")
    print(f"Epochs: {EPOCHS}, Batch Size: {BATCH_SIZE}, LR: {LR}")

    results = {}
    
    # 1. Xavier (Glorot) Uniform - Good for Sigmoid/Tanh, okay for ReLU
    results['Xavier Uniform'] = run_experiment("Xavier Uniform", init_xavier_uniform, 'blue')
    
    # 2. He (Kaiming) Normal - Designed for ReLU
    results['He Normal'] = run_experiment("He Normal", init_he_normal, 'green')
    
    # 3. Standard Random Normal (Small Std) - Baseline/Naive
    results['Random Normal (std=0.01)'] = run_experiment("Random Normal (std=0.01)", 
                                                        lambda m: init_random_normal(m, std=0.01), 'red')
    
    # 4. Random Normal (Large Std) - Exploding/Vanishing Gradients Demo
    results['Random Normal (std=1.0)'] = run_experiment("Random Normal (std=1.0)", 
                                                        lambda m: init_random_normal(m, std=1.0), 'orange')

    # --- Plotting ---
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'Day 129: Weight Initialization Comparison (MNIST MLP)\nArchitecture: {HIDDEN_LAYERS}', fontsize=14)
    
    epochs_range = range(1, EPOCHS + 1)
    
    # Train Loss
    ax = axes[0, 0]
    for name, (hist, color) in results.items():
        ax.plot(epochs_range, hist['train_loss'], label=name, color=color, marker='o', markersize=3)
    ax.set_title('Training Loss')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Cross Entropy Loss')
    ax.legend(fontsize=8)
    ax.set_yscale('log')

    # Test Loss
    ax = axes[0, 1]
    for name, (hist, color) in results.items():
        ax.plot(epochs_range, hist['test_loss'], label=name, color=color, marker='o', markersize=3)
    ax.set_title('Test Loss')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Cross Entropy Loss')
    ax.legend(fontsize=8)
    ax.set_yscale('log')

    # Train Accuracy
    ax = axes[1, 0]
    for name, (hist, color) in results.items():
        ax.plot(epochs_range, hist['train_acc'], label=name, color=color, marker='o', markersize=3)
    ax.set_title('Training Accuracy')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Accuracy (%)')
    ax.legend(fontsize=8)

    # Test Accuracy
    ax = axes[1, 1]
    for name, (hist, color) in results.items():
        ax.plot(epochs_range, hist['test_acc'], label=name, color=color, marker='o', markersize=3)
    ax.set_title('Test Accuracy')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Accuracy (%)')
    ax.legend(fontsize=8)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    # Save plot
    output_path = "day129_init_comparison.png"
    plt.savefig(output_path, dpi=150)
    print(f"\nPlot saved to {os.path.abspath(output_path)}")
    
    # Print Summary Table
    print("\n" + "="*60)
    print(f"{'Strategy':<30} | {'Best Test Acc':>12} | {'Final Train Acc':>14}")
    print("-"*60)
    for name, (hist, _) in results.items():
        print(f"{name:<30} | {max(hist['test_acc']):>11.2f}% | {hist['train_acc'][-1]:>13.2f}%")
    print("="*60)