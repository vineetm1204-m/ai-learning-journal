import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt

# Day 133: Universal Approximation Theorem Mini-Experiment
# Demonstrates that a 1-hidden-layer MLP can approximate any continuous function
# given sufficient width (neurons).

torch.manual_seed(133)
np.random.seed(133)

# Target function: continuous, non-linear, non-polynomial
def target_fn(x):
    return np.sin(2 * x) + 0.5 * np.cos(5 * x) + 0.2 * x

# Generate data
n_samples = 500
x_np = np.linspace(-3, 3, n_samples).reshape(-1, 1).astype(np.float32)
y_np = target_fn(x_np).astype(np.float32)

x_tensor = torch.from_numpy(x_np)
y_tensor = torch.from_numpy(y_np)

# Simple MLP with 1 hidden layer, variable width
class ShallowNet(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden_size),
            nn.Tanh(),  # Non-polynomial activation (required by UAT)
            nn.Linear(hidden_size, 1)
        )
    def forward(self, x):
        return self.net(x)

# Training function
def train_model(hidden_size, epochs=2000, lr=0.01):
    model = ShallowNet(hidden_size)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    losses = []
    for epoch in range(epochs):
        optimizer.zero_grad()
        pred = model(x_tensor)
        loss = criterion(pred, y_tensor)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return model, losses

# Experiment: vary hidden layer width
widths = [2, 5, 10, 20, 50, 100]
results = {}

print(f"Day 133: Universal Approximation Theorem Experiment")
print(f"Target: sin(2x) + 0.5*cos(5x) + 0.2x on [-3, 3]")
print(f"{'Width':>6} | {'Final MSE':>12} | {'Params':>8}")
print("-" * 35)

for w in widths:
    model, losses = train_model(w, epochs=3000, lr=0.02)
    final_loss = losses[-1]
    n_params = sum(p.numel() for p in model.parameters())
    results[w] = (model, losses, final_loss)
    print(f"{w:>6} | {final_loss:>12.6f} | {n_params:>8}")

# Visualization
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()

x_plot = np.linspace(-3, 3, 1000).reshape(-1, 1).astype(np.float32)
x_plot_tensor = torch.from_numpy(x_plot)
y_true = target_fn(x_plot)

for idx, w in enumerate(widths):
    model, losses, _ = results[w]
    model.eval()
    with torch.no_grad():
        y_pred = model(x_plot_tensor).numpy().flatten()
    
    ax = axes[idx]
    ax.plot(x_plot, y_true, 'k-', label='Target', linewidth=2, alpha=0.7)
    ax.plot(x_plot, y_pred, 'r--', label=f'Width={w}', linewidth=1.5)
    ax.scatter(x_np, y_np, s=5, c='gray', alpha=0.3, label='Train pts')
    ax.set_title(f'Hidden Units: {w} (MSE: {results[w][2]:.4f})')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

plt.suptitle('Day 133: Universal Approximation Theorem - Width vs Approximation Quality', fontsize=14)
plt.tight_layout()
plt.savefig('day133_uat_experiment.png', dpi=150)
print("\nPlot saved as 'day133_uat_experiment.png'")

# Loss curves
plt.figure(figsize=(10, 5))
for w in widths:
    _, losses, _ = results[w]
    plt.plot(losses, label=f'Width={w}', alpha=0.8)
plt.yscale('log')
plt.xlabel('Epoch')
plt.ylabel('MSE Loss (log)')
plt.title('Training Convergence by Network Width')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('day133_loss_curves.png', dpi=150)
print("Loss curves saved as 'day133_loss_curves.png'")

print("\nConclusion: As width increases, approximation error decreases,")
print("validating the Universal Approximation Theorem for continuous functions.")