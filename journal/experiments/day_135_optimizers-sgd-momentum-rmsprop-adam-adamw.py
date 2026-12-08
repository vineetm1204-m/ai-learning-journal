import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import math
import os

# ==========================================
# Configuration
# ==========================================
SEED = 135
torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS_ROSENBROCK = 200
EPOCHS_SPIRAL = 100
LR = 0.01
MOMENTUM = 0.9
WEIGHT_DECAY = 1e-4
RESULTS_DIR = "day135_results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ==========================================
# 1. Rosenbrock Function Optimization (2D Visualization)
# ==========================================
def rosenbrock(x, y, a=1, b=100):
    return (a - x)**2 + b * (y - x**2)**2

class RosenbrockParam(nn.Module):
    def __init__(self, init_x=-2.0, init_y=2.0):
        super().__init__()
        self.params = nn.Parameter(torch.tensor([init_x, init_y], dtype=torch.float32))

    def forward(self):
        x, y = self.params[0], self.params[1]
        return rosenbrock(x, y)

def run_rosenbrock(optimizer_class, optimizer_kwargs, steps=EPOCHS_ROSENBROCK):
    model = RosenbrockParam().to(DEVICE)
    opt = optimizer_class(model.parameters(), **optimizer_kwargs)
    path = []
    losses = []
    for _ in range(steps):
        opt.zero_grad()
        loss = model()
        loss.backward()
        opt.step()
        with torch.no_grad():
            path.append(model.params.cpu().numpy().copy())
            losses.append(loss.item())
    return np.array(path), np.array(losses)

# ==========================================
# 2. Spiral Classification (Neural Network)
# ==========================================
def generate_spiral_data(n_samples=1000, noise=0.3):
    n = n_samples // 2
    t = np.linspace(0, 4 * np.pi, n)
    r = t
    x1 = np.stack([r * np.cos(t), r * np.sin(t)], axis=1)
    x2 = np.stack([-r * np.cos(t), -r * np.sin(t)], axis=1)
    X = np.vstack([x1, x2]) + np.random.randn(n_samples, 2) * noise
    y = np.hstack([np.zeros(n), np.ones(n)])
    idx = np.random.permutation(n_samples)
    return torch.tensor(X[idx], dtype=torch.float32), torch.tensor(y[idx], dtype=torch.long)

class SimpleMLP(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=64, output_dim=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
    def forward(self, x): return self.net(x)

def run_spiral(optimizer_class, optimizer_kwargs, epochs=EPOCHS_SPIRAL):
    X, y = generate_spiral_data()
    X, y = X.to(DEVICE), y.to(DEVICE)
    model = SimpleMLP().to(DEVICE)
    opt = optimizer_class(model.parameters(), **optimizer_kwargs)
    criterion = nn.CrossEntropyLoss()
    losses, accs = [], []
    for _ in range(epochs):
        opt.zero_grad()
        logits = model(X)
        loss = criterion(logits, y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
        accs.append((logits.argmax(1) == y).float().mean().item())
    return np.array(losses), np.array(accs)

# ==========================================
# Optimizer Configurations
# ==========================================
optimizers_config = {
    "SGD":           (optim.SGD,           {"lr": LR}),
    "SGD+Momentum":  (optim.SGD,           {"lr": LR, "momentum": MOMENTUM}),
    "RMSProp":       (optim.RMSprop,       {"lr": LR, "momentum": MOMENTUM}),
    "Adam":          (optim.Adam,          {"lr": LR, "weight_decay": WEIGHT_DECAY}),
    "AdamW":         (optim.AdamW,         {"lr": LR, "weight_decay": WEIGHT_DECAY}),
}

# ==========================================
# Main Execution
# ==========================================
print(f"Running Day 135 Optimizer Comparison on {DEVICE}...")
print("=" * 60)

rosenbrock_results = {}
spiral_results = {}

for name, (opt_class, kwargs) in optimizers_config.items():
    print(f"\n--- Testing {name} ---")
    
    # 1. Rosenbrock
    path, losses_r = run_rosenbrock(opt_class, kwargs)
    rosenbrock_results[name] = (path, losses_r)
    print(f"  Rosenbrock Final Loss: {losses_r[-1]:.6f} | Params: {path[-1]}")

    # 2. Spiral
    losses_s, accs = run_spiral(opt_class, kwargs)
    spiral_results[name] = (losses_s, accs)
    print(f"  Spiral Final Loss: {losses_s[-1]:.4f} | Acc: {accs[-1]:.4f}")

# ==========================================
# Plotting
# ==========================================
fig = plt.figure(figsize=(18, 10))
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], width_ratios=[1, 1, 1])

# --- Row 0: Rosenbrock Contour + Paths ---
ax_contour = fig.add_subplot(gs[0, 0])
x = np.linspace(-2.5, 2.5, 400)
y = np.linspace(-1.5, 3.5, 400)
X, Y = np.meshgrid(x, y)
Z = rosenbrock(X, Y)
# Log scale for better visualization
ax_contour.contour(X, Y, Z, levels=np.logspace(-1, 4, 20), cmap='viridis', alpha=0.6)
ax_contour.plot(1, 1, 'r*', markersize=15, label='Global Min (1,1)')
colors = plt.cm.tab10(np.linspace(0, 1, len(optimizers_config)))
for idx, (name, (path, _)) in enumerate(rosenbrock_results.items()):
    ax_contour.plot(path[:, 0], path[:, 1], '-o', markersize=2, linewidth=1.5, label=name, color=colors[idx], alpha=0.8)
ax_contour.set_title("Rosenbrock Optimization Paths")
ax_contour.set_xlabel("x"); ax_contour.set_ylabel("y")
ax_contour.legend(fontsize=8, loc='upper left')
ax_contour.set_xlim(-2.5, 2.5); ax_contour.set_ylim(-1.5, 3.5)
ax_contour.set_aspect('equal')

# --- Row 0: Rosenbrock Loss Curves ---
ax_ros_loss = fig.add_subplot(gs[0, 1])
for idx, (name, (_, losses)) in enumerate(rosenbrock_results.items()):
    ax_ros_loss.semilogy(losses, label=name, color=colors[idx])
ax_ros_loss.set_title("Rosenbrock Loss Convergence (Log Scale)")
ax_ros_loss.set_xlabel("Step"); ax_ros_loss.set_ylabel("Loss")
ax_ros_loss.legend(fontsize=8); ax_ros_loss.grid(True, alpha=0.3)

# --- Row 0: Rosenbrock Distance to Optimum ---
ax_ros_dist = fig.add_subplot(gs[0, 2])
for idx, (name, (path, _)) in enumerate(rosenbrock_results.items()):
    dist = np.linalg.norm(path - np.array([1.0, 1.0]), axis=1)
    ax_ros_dist.semilogy(dist, label=name, color=colors[idx])
ax_ros_dist.set_title("Distance to Optimum (1,1)")
ax_ros_dist.set_xlabel("Step"); ax_ros_dist.set_ylabel("L2 Distance")
ax_ros_dist.legend(fontsize=8); ax_ros_dist.grid(True, alpha=0.3)

# --- Row 1: Spiral Loss Curves ---
ax_sp_loss = fig.add_subplot(gs[1, 0])
for idx, (name, (losses, _)) in enumerate(spiral_results.items()):
    ax_sp_loss.plot(losses, label=name, color=colors[idx])
ax_sp_loss.set_title("Spiral Classification Loss")
ax_sp_loss.set_xlabel("Epoch"); ax_sp_loss.set_ylabel("Cross Entropy Loss")
ax_sp_loss.legend(fontsize=8); ax_sp_loss.grid(True, alpha=0.3)

# --- Row 1: Spiral Accuracy Curves ---
ax_sp_acc = fig.add_subplot(gs[1, 1])
for idx, (name, (_, accs)) in enumerate(spiral_results.items()):
    ax_sp_acc.plot(accs, label=name, color=colors[idx])
ax_sp_acc.set_title("Spiral Classification Accuracy")
ax_sp_acc.set_xlabel("Epoch"); ax_sp_acc.set_ylabel("Accuracy")
ax_sp_acc.legend(fontsize=8); ax_sp_acc.grid(True, alpha=0.3)

# --- Row 1: Spiral Decision Boundary (Best Optimizer - AdamW usually) ---
ax_sp_db = fig.add_subplot(gs[1, 2])
best_name = "AdamW" # Default assumption
if best_name not in spiral_results: best_name = list(spiral_results.keys())[-1]

# Retrain best for visualization
X_vis, y_vis = generate_spiral_data(500)
X_vis, y_vis = X_vis.to(DEVICE), y_vis.to(DEVICE)
model_vis = SimpleMLP().to(DEVICE)
opt_class, kwargs = optimizers_config[best_name]
opt_vis = opt_class(model_vis.parameters(), **kwargs)
criterion = nn.CrossEntropyLoss()
for _ in range(50): # Quick train
    opt_vis.zero_grad(); loss = criterion(model_vis(X_vis), y_vis); loss.backward(); opt_vis.step()

model_vis.eval()
with torch.no_grad():
    h = 0.02
    x_min, x_max = X_vis[:, 0].min()-1, X_vis[:, 0].max()+1
    y_min, y_max = X_vis[:, 1].min()-1, X_vis[:, 1].max()+1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    grid = torch.tensor(np.c_[xx.ravel(), yy.ravel()], dtype=torch.float32).to(DEVICE)
    Z = model_vis(grid).argmax(1).cpu().numpy().reshape(xx.shape)
    ax_sp_db.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.RdYlBu)
    ax_sp_db.scatter(X_vis[:, 0].cpu(), X_vis[:, 1].cpu(), c=y_vis.cpu(), cmap=plt.cm.RdYlBu, edgecolors='k', s=20)
ax_sp_db.set_title(f"Decision Boundary ({best_name})")
ax_sp_db.set_xlabel("x1"); ax_sp_db.set_ylabel("x2")

plt.suptitle("Day 135: Optimizer Comparison (SGD, Momentum, RMSProp, Adam, AdamW)", fontsize=16, y=0.995)
plt.tight_layout(rect=[0, 0, 1, 0.97])
save_path = os.path.join(RESULTS_DIR, "day135_optimizer_comparison.png")
plt.savefig(save_path, dpi=150)
print(f"\nPlot saved to {save_path}")

# ==========================================
# Summary Table
# ==========================================
print("\n" + "=" * 60)
print("FINAL SUMMARY")
print("=" * 60)
print(f"{'Optimizer':<18} | {'Rosenbrock Loss':>16} | {'Spiral Loss':>12} | {'Spiral Acc':>10}")
print("-" * 60)
for name in optimizers_config.keys():
    r_loss = rosenbrock_results[name][1][-1]
    s_loss, s_acc = spiral_results[name]
    print(f"{name:<18} | {r_loss:>16.6f} | {s_loss[-1]:>12.4f} | {s_acc[-1]:>10.4f}")
print("=" * 60)