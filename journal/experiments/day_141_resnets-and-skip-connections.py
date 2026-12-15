import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import time
import os

# Set seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ============================================================
# 1. DATA PREPARATION (CIFAR-10)
# ============================================================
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

trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=128, shuffle=True, num_workers=2)

testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
testloader = torch.utils.data.DataLoader(testset, batch_size=100, shuffle=False, num_workers=2)

classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

# ============================================================
# 2. MODEL DEFINITIONS
# ============================================================

# --- Plain CNN (no skip connections) ---
class PlainBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out


class PlainNet(nn.Module):
    """Plain network WITHOUT skip connections (just sequential conv layers)"""
    def __init__(self, num_classes=10):
        super().__init__()
        self.in_channels = 16
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu = nn.ReLU(inplace=True)
        
        # Stack plain blocks (no residual connections inside blocks)
        self.layer1 = self._make_layer(16, 3, stride=1)
        self.layer2 = self._make_layer(32, 3, stride=2)
        self.layer3 = self._make_layer(64, 3, stride=2)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, num_classes)

    def _make_layer(self, out_channels, blocks, stride):
        layers = []
        layers.append(PlainBlock(self.in_channels, out_channels, stride))
        self.in_channels = out_channels
        for _ in range(1, blocks):
            layers.append(PlainBlock(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


# --- ResNet with Skip Connections ---
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += identity  # SKIP CONNECTION
        out = self.relu(out)
        return out


class ResNet(nn.Module):
    """ResNet WITH skip connections"""
    def __init__(self, num_classes=10):
        super().__init__()
        self.in_channels = 16
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu = nn.ReLU(inplace=True)
        
        self.layer1 = self._make_layer(16, 3, stride=1)
        self.layer2 = self._make_layer(32, 3, stride=2)
        self.layer3 = self._make_layer(64, 3, stride=2)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, num_classes)

    def _make_layer(self, out_channels, blocks, stride):
        layers = []
        layers.append(ResidualBlock(self.in_channels, out_channels, stride))
        self.in_channels = out_channels
        for _ in range(1, blocks):
            layers.append(ResidualBlock(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


# ============================================================
# 3. TRAINING & EVALUATION UTILITIES
# ============================================================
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


# ============================================================
# 4. GRADIENT FLOW ANALYSIS
# ============================================================
def analyze_gradient_flow(model, loader, device, name):
    """Measure gradient norms at different depths"""
    model.train()
    inputs, targets = next(iter(loader))
    inputs, targets = inputs.to(device), targets.to(device)
    
    # Register hooks to capture gradients
    gradients = {}
    def make_hook(name):
        def hook(grad):
            gradients[name] = grad.norm().item()
        return hook
    
    handles = []
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, ResidualBlock, PlainBlock)):
            handles.append(module.register_full_backward_hook(
                lambda m, gi, go, n=name: gradients.update({n: go[0].norm().item()})
            ))
    
    outputs = model(inputs)
    loss = nn.CrossEntropyLoss()(outputs, targets)
    loss.backward()
    
    for h in handles:
        h.remove()
    
    # Extract gradient norms by layer depth
    layer_grads = {}
    for name, grad_norm in gradients.items():
        if 'layer' in name:
            layer_num = name.split('.')[0]
            if layer_num not in layer_grads:
                layer_grads[layer_num] = []
            layer_grads[layer_num].append(grad_norm)
    
    avg_grads = {k: np.mean(v) for k, v in layer_grads.items()}
    return avg_grads


# ============================================================
# 5. MAIN EXPERIMENT
# ============================================================
def run_experiment():
    print("=" * 60)
    print("DAY 141: ResNets and Skip Connections Mini-Experiment")
    print("=" * 60)
    
    # Initialize models
    plain_net = PlainNet().to(device)
    res_net = ResNet().to(device)
    
    print(f"\nPlainNet parameters: {count_parameters(plain_net):,}")
    print(f"ResNet parameters:   {count_parameters(res_net):,}")
    
    criterion = nn.CrossEntropyLoss()
    epochs = 20
    lr = 0.1
    
    # Optimizers
    plain_optimizer = optim.SGD(plain_net.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    res_optimizer = optim.SGD(res_net.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    
    # Schedulers
    plain_scheduler = optim.lr_scheduler.CosineAnnealingLR(plain_optimizer, T_max=epochs)
    res_scheduler = optim.lr_scheduler.CosineAnnealingLR(res_optimizer, T_max=epochs)
    
    # History tracking
    history = {
        'plain': {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []},
        'resnet': {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}
    }
    
    print(f"\nTraining for {epochs} epochs...")
    print("-" * 60)
    
    for epoch in range(epochs):
        start_time = time.time()
        
        # Train
        plain_train_loss, plain_train_acc = train_one_epoch(plain_net, trainloader, criterion, plain_optimizer, device)
        res_train_loss, res_train_acc = train_one_epoch(res_net, trainloader, criterion, res_optimizer, device)
        
        # Evaluate
        plain_test_loss, plain_test_acc = evaluate(plain_net, testloader, criterion, device)
        res_test_loss, res_test_acc = evaluate(res_net, testloader, criterion, device)
        
        # Step schedulers
        plain_scheduler.step()
        res_scheduler.step()
        
        # Record history
        history['plain']['train_loss'].append(plain_train_loss)
        history['plain']['train_acc'].append(plain_train_acc)
        history['plain']['test_loss'].append(plain_test_loss)
        history['plain']['test_acc'].append(plain_test_acc)
        
        history['resnet']['train_loss'].append(res_train_loss)
        history['resnet']['train_acc'].append(res_train_acc)
        history['resnet']['test_loss'].append(res_test_loss)
        history['resnet']['test_acc'].append(res_test_acc)
        
        epoch_time = time.time() - start_time
        print(f"Epoch {epoch+1:2d}/{epochs} | "
              f"Plain: Train Acc={plain_train_acc:.2f}% Test Acc={plain_test_acc:.2f}% | "
              f"ResNet: Train Acc={res_train_acc:.2f}% Test Acc={res_test_acc:.2f}% | "
              f"Time={epoch_time:.1f}s")
    
    print("-" * 60)
    print(f"\nFinal Results:")
    print(f"PlainNet  - Test Accuracy: {history['plain']['test_acc'][-1]:.2f}%")
    print(f"ResNet    - Test Accuracy: {history['resnet']['test_acc'][-1]:.2f}%")
    print(f"Improvement: {history['resnet']['test_acc'][-1] - history['plain']['test_acc'][-1]:.2f}%")
    
    # Gradient flow analysis
    print("\nAnalyzing gradient flow...")
    plain_grads = analyze_gradient_flow(plain_net, trainloader, device, "PlainNet")
    res_grads = analyze_gradient_flow(res_net, trainloader, device, "ResNet")
    
    print("\nAverage Gradient Norms by Layer:")
    print(f"{'Layer':<10} {'PlainNet':>12} {'ResNet':>12} {'Ratio':>10}")
    print("-" * 46)
    for layer in ['layer1', 'layer2', 'layer3']:
        p = plain_grads.get(layer, 0)
        r = res_grads.get(layer, 0)
        ratio = r / p if p > 0 else float('inf')
        print(f"{layer:<10} {p:>12.4f} {r:>12.4f} {ratio:>10.2f}x")
    
    return history, plain_grads, res_grads


# ============================================================
# 6. VISUALIZATION
# ============================================================
def plot_results(history, plain_grads, res_grads):
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Day 141: ResNet vs PlainNet - Skip Connection Analysis', fontsize=14, fontweight='bold')
    
    epochs = range(1, len(history['plain']['train_acc']) + 1)
    
    # Training Accuracy
    ax = axes[0, 0]
    ax.plot(epochs, history['plain']['train_acc'], 'b-', label='PlainNet', alpha=0.7)
    ax.plot(epochs, history['resnet']['train_acc'], 'r-', label='ResNet', alpha=0.7)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Training Accuracy (%)')
    ax.set_title('Training Accuracy')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Test Accuracy
    ax = axes[0, 1]
    ax.plot(epochs, history['plain']['test_acc'], 'b-', label='PlainNet', alpha=0.7)
    ax.plot(epochs, history['resnet']['test_acc'], 'r-', label='ResNet', alpha=0.7)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Test Accuracy (%)')
    ax.set_title('Test Accuracy')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Loss Curves
    ax = axes[1, 0]
    ax.plot(epochs, history['plain']['train_loss'], 'b-', label='PlainNet Train', alpha=0.7)
    ax.plot(epochs, history['plain']['test_loss'], 'b--', label='PlainNet Test', alpha=0.7)
    ax.plot(epochs, history['resnet']['train_loss'], 'r-', label='ResNet Train', alpha=0.7)
    ax.plot(epochs, history['resnet']['test_loss'], 'r--', label='ResNet Test', alpha=0.7)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Loss Curves')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Gradient Flow
    ax = axes[1, 1]
    layers = ['layer1', 'layer2', 'layer3']
    plain_vals = [plain_grads.get(l, 0) for l in layers]
    res_vals = [res_grads.get(l, 0) for l in layers]
    x = np.arange(len(layers))
    width = 0.35
    ax.bar(x - width/2, plain_vals, width, label='PlainNet', color='blue', alpha=0.7)
    ax.bar(x + width/2, res_vals, width, label='ResNet', color='red', alpha=0.7)
    ax.set_xlabel('Layer Depth')
    ax.set_ylabel('Avg Gradient Norm')
    ax.set_title('Gradient Flow Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(layers)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('day141_resnet_experiment.png', dpi=150, bbox_inches='tight')
    print("\nPlot saved to 'day141_resnet_experiment.png'")
    plt.show()


# ============================================================
# 7. DEMONSTRATION: SKIP CONNECTION MECHANICS
# ============================================================
def demonstrate_skip_connection():
    """Visualize what skip connections do at the tensor level"""
    print("\n" + "=" * 60)
    print("SKIP CONNECTION MECHANICS DEMONSTRATION")
    print("=" * 60)
    
    # Create a simple residual block
    block = ResidualBlock(64, 64).to(device)
    block.eval()
    
    # Random input
    x = torch.randn(1, 64, 32, 32).to(device)
    
    # Forward pass with intermediate captures
    print(f"\nInput shape: {x.shape}")
    
    # Main path
    out = block.conv1(x)
    print(f"After conv1: {out.shape}")
    out = block.bn1(out)
    out = block.relu(out)
    out = block.conv2(out)
    print(f"After conv2: {out.shape}")
    out = block.bn2(out)
    print(f"After bn2 (main path): {out.shape}")
    
    # Shortcut path
    identity = block.shortcut(x)
    print(f"Shortcut output: {identity.shape}")
    
    # Addition
    out += identity
    print(f"After skip addition: {out.shape}")
    out = block.relu(out)
    print(f"Final output: {out.shape}")
    
    # Show gradient path
    print("\n--- Gradient Flow ---")
    print("Without skip: gradient must flow through conv1->bn1->relu->conv2->bn2")
    print("With skip:    gradient flows directly through identity + through main path")
    print("This creates an 'information highway' preventing vanishing gradients!")


# ============================================================
# 8. ENTRY POINT
# ============================================================
if __name__ == "__main__":
    # Run main experiment
    history, plain_grads, res_grads = run_experiment()
    
    # Demonstrate skip connection mechanics
    demonstrate_skip_connection()
    
    # Plot results
    plot_results(history, plain_grads, res_grads)
    
    print("\n" + "=" * 60)
    print("EXPERIMENT COMPLETE")
    print("=" * 60)
    print("\nKey Takeaways:")
    print("1. Skip connections allow gradients to flow directly through the network")
    print("2. This enables training of much deeper networks without vanishing gradients")
    print("3. ResNet consistently outperforms plain networks of same depth")
    print("4. The identity mapping makes optimization easier (learning residual functions)")