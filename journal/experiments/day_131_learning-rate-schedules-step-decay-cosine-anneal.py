import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------
EPOCHS = 100
INIT_LR = 0.1
MOMENTUM = 0.9
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

# ------------------------------------------------------------
# Toy Problem: Quadratic Bowl f(x, y) = (x-3)^2 + (y+2)^2
# Minimum at (3, -2), value 0.
# ------------------------------------------------------------
class QuadraticBowl(nn.Module):
    def __init__(self):
        super().__init__()
        # Start far from optimum
        self.params = nn.Parameter(torch.tensor([-5.0, 5.0]))

    def forward(self):
        x, y = self.params
        return (x - 3.0) ** 2 + (y + 2.0) ** 2

# ------------------------------------------------------------
# Scheduler Definitions (Manual implementations for transparency)
# ------------------------------------------------------------
def get_step_decay_lr(optimizer, epoch, init_lr, step_size=30, gamma=0.1):
    """Step Decay: lr = init_lr * gamma^(epoch // step_size)"""
    lr = init_lr * (gamma ** (epoch // step_size))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    return lr

def get_cosine_annealing_lr(optimizer, epoch, init_lr, t_max, eta_min=0):
    """Cosine Annealing: lr = eta_min + 0.5*(init_lr-eta_min)*(1+cos(pi*epoch/T_max))"""
    lr = eta_min + 0.5 * (init_lr - eta_min) * (1 + np.cos(np.pi * epoch / t_max))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    return lr

def get_cosine_warm_restarts_lr(optimizer, epoch, init_lr, t_0, t_mult=1, eta_min=0):
    """Cosine Annealing with Warm Restarts (SGDR)."""
    # Determine current cycle
    t_cur = epoch
    t_i = t_0
    cycle = 0
    while t_cur >= t_i:
        t_cur -= t_i
        t_i *= t_mult
        cycle += 1
    
    lr = eta_min + 0.5 * (init_lr - eta_min) * (1 + np.cos(np.pi * t_cur / t_i))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    return lr

# ------------------------------------------------------------
# Training Loop
# ------------------------------------------------------------
def run_experiment(scheduler_fn, scheduler_kwargs, label):
    model = QuadraticBowl()
    optimizer = optim.SGD(model.parameters(), lr=INIT_LR, momentum=MOMENTUM)
    
    losses = []
    lrs = []
    trajectories = []

    for epoch in range(EPOCHS):
        # 1. Update LR
        current_lr = scheduler_fn(optimizer, epoch, INIT_LR, **scheduler_kwargs)
        lrs.append(current_lr)

        # 2. Forward / Backward
        optimizer.zero_grad()
        loss = model()
        loss.backward()
        optimizer.step()

        # 3. Logging
        losses.append(loss.item())
        trajectories.append(model.params.detach().numpy().copy())

    return np.array(losses), np.array(lrs), np.array(trajectories)

# ------------------------------------------------------------
# Run All Schedules
# ------------------------------------------------------------
configs = {
    "Step Decay (γ=0.1, step=30)": (get_step_decay_lr, {"step_size": 30, "gamma": 0.1}),
    "Cosine Annealing (T_max=100)": (get_cosine_annealing_lr, {"t_max": EPOCHS, "eta_min": 1e-6}),
    "Cosine Warm Restarts (T_0=25)": (get_cosine_warm_restarts_lr, {"t_0": 25, "t_mult": 1, "eta_min": 1e-6}),
}

results = {}
for label, (fn, kwargs) in configs.items():
    print(f"Running: {label}...")
    losses, lrs, traj = run_experiment(fn, kwargs, label)
    results[label] = {"loss": losses, "lr": lrs, "traj": traj}

# ------------------------------------------------------------
# Visualization
# ------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
fig.suptitle("Day 131: Learning Rate Schedule Comparison on Quadratic Bowl", fontsize=14)

# Row 0: Learning Rate Schedules
# Row 1: Loss Curves (Log Scale)
# Row 2 (implicit via twin axes or separate): Trajectories (contour plot)

# We have 3 schedules, 2 rows (LR, Loss), 3 cols.
# Let's do: Col 0: Step, Col 1: Cosine, Col 2: Warm Restarts
# Row 0: LR vs Epoch
# Row 1: Loss vs Epoch
# Row 2: Parameter Trajectory on Contour

# Create contour data for trajectory plots
x = np.linspace(-6, 6, 100)
y = np.linspace(-6, 6, 100)
X, Y = np.meshgrid(x, y)
Z = (X - 3)**2 + (Y + 2)**2
levels = np.logspace(-1, 3, 20)

for idx, (label, data) in enumerate(results.items()):
    # --- Plot LR Schedule ---
    ax_lr = axes[0, idx]
    ax_lr.plot(data["lr"], color='tab:blue', linewidth=2)
    ax_lr.set_title(f"{label}\nLearning Rate", fontsize=10)
    ax_lr.set_xlabel("Epoch")
    ax_lr.set_ylabel("LR")
    ax_lr.set_yscale('log')
    ax_lr.grid(True, alpha=0.3)

    # --- Plot Loss Curve ---
    ax_loss = axes[1, idx]
    ax_loss.plot(data["loss"], color='tab:red', linewidth=2)
    ax_loss.set_title("Training Loss", fontsize=10)
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss (Log Scale)")
    ax_loss.set_yscale('log')
    ax_loss.grid(True, alpha=0.3)

    # --- Plot Trajectory (Overlay on Row 1 or new row? Let's make a 3rd row) ---
    # Re-structure to 3 rows.
    
# Re-structuring layout for 3 rows: LR, Loss, Trajectory
plt.close(fig)
fig, axes = plt.subplots(3, 3, figsize=(15, 12))
fig.suptitle("Day 131: Learning Rate Schedules — Step Decay vs Cosine Annealing vs Warm Restarts", fontsize=14)

for idx, (label, data) in enumerate(results.items()):
    traj = data["traj"]
    
    # 1. LR Schedule
    ax = axes[0, idx]
    ax.plot(data["lr"], color='tab:blue', lw=2)
    ax.set_title(f"{label}", fontsize=11, fontweight='bold')
    ax.set_ylabel("Learning Rate")
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    if idx == 0: ax.set_ylabel("Learning Rate (Log)")

    # 2. Loss Curve
    ax = axes[1, idx]
    ax.plot(data["loss"], color='tab:red', lw=2)
    ax.set_ylabel("Loss (Log Scale)")
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    if idx == 0: ax.set_ylabel("Loss (Log)")

    # 3. Optimization Trajectory
    ax = axes[2, idx]
    ax.contour(X, Y, Z, levels=levels, cmap='viridis', alpha=0.6, linewidths=0.5)
    ax.plot(traj[:, 0], traj[:, 1], 'o-', color='white', markersize=3, linewidth=1.5, markeredgecolor='black', label='Trajectory')
    ax.plot(3, -2, 'r*', markersize=15, label='Global Min (3, -2)')
    ax.plot(traj[0, 0], traj[0, 1], 'go', markersize=8, label='Start')
    ax.set_xlabel("Param X")
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    if idx == 0: 
        ax.set_ylabel("Param Y")
        ax.legend(fontsize=8, loc='upper right')
    ax.set_title("Optimization Path", fontsize=10)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("day131_lr_schedules.png", dpi=150)
print("Plot saved to day131_lr_schedules.png")

# ------------------------------------------------------------
# Quantitative Summary
# ------------------------------------------------------------
print("\n--- Final Loss Comparison ---")
for label, data in results.items():
    final_loss = data["loss"][-1]
    final_dist = np.linalg.norm(data["traj"][-1] - np.array([3.0, -2.0]))
    print(f"{label:35s} | Final Loss: {final_loss:.2e} | Dist to Optimum: {final_dist:.4f}")