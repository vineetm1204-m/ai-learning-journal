import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import os

# --- Configuration ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# Hyperparameters
INPUT_DIM = 1
HIDDEN_DIM = 128
OUTPUT_DIM = 1
N_SAMPLES = 200
BATCH_SIZE = 32
EPOCHS = 200
LR = 1e-3
WEIGHT_DECAY_L2 = 1e-4
L1_LAMBDA = 1e-5
DROPOUT_P = 0.3

# --- 1. Synthetic Data Generation (Noisy Sine Wave) ---
def generate_data(n_samples=N_SAMPLES):
    X = np.linspace(-2 * np.pi, 2 * np.pi, n_samples).reshape(-1, 1)
    y = np.sin(X) + 0.1 * np.random.randn(n_samples, 1) # Noise
    # Split
    split = int(0.8 * n_samples)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    
    train_ds = torch.utils.data.TensorDataset(
        torch.FloatTensor(X_train), torch.FloatTensor(y_train)
    )
    val_ds = torch.utils.data.TensorDataset(
        torch.FloatTensor(X_val), torch.FloatTensor(y_val)
    )
    return train_ds, val_ds, (X, y)

train_ds, val_ds, (X_full, y_full) = generate_data()
train_loader = torch.utils.data.DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = torch.utils.data.DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

# --- 2. Model Definitions ---

class BaselineNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(INPUT_DIM, HIDDEN_DIM), nn.ReLU(),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM), nn.ReLU(),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM), nn.ReLU(),
            nn.Linear(HIDDEN_DIM, OUTPUT_DIM)
        )
    def forward(self, x): return self.net(x)

class L1Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(INPUT_DIM, HIDDEN_DIM), nn.ReLU(),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM), nn.ReLU(),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM), nn.ReLU(),
            nn.Linear(HIDDEN_DIM, OUTPUT_DIM)
        )
    def forward(self, x): return self.net(x)

class L2Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(INPUT_DIM, HIDDEN_DIM), nn.ReLU(),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM), nn.ReLU(),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM), nn.ReLU(),
            nn.Linear(HIDDEN_DIM, OUTPUT_DIM)
        )
    def forward(self, x): return self.net(x)

class DropoutNet(nn.Module):
    def __init__(self, p=DROPOUT_P):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(INPUT_DIM, HIDDEN_DIM), nn.ReLU(), nn.Dropout(p),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM), nn.ReLU(), nn.Dropout(p),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM), nn.ReLU(), nn.Dropout(p),
            nn.Linear(HIDDEN_DIM, OUTPUT_DIM)
        )
    def forward(self, x): return self.net(x)

class BatchNormNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(INPUT_DIM, HIDDEN_DIM), nn.BatchNorm1d(HIDDEN_DIM), nn.ReLU(),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM), nn.BatchNorm1d(HIDDEN_DIM), nn.ReLU(),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM), nn.BatchNorm1d(HIDDEN_DIM), nn.ReLU(),
            nn.Linear(HIDDEN_DIM, OUTPUT_DIM)
        )
    def forward(self, x): return self.net(x)

class ComboNet(nn.Module):
    """L2 (via optimizer) + Dropout + BatchNorm"""
    def __init__(self, p=DROPOUT_P):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(INPUT_DIM, HIDDEN_DIM), nn.BatchNorm1d(HIDDEN_DIM), nn.ReLU(), nn.Dropout(p),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM), nn.BatchNorm1d(HIDDEN_DIM), nn.ReLU(), nn.Dropout(p),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM), nn.BatchNorm1d(HIDDEN_DIM), nn.ReLU(), nn.Dropout(p),
            nn.Linear(HIDDEN_DIM, OUTPUT_DIM)
        )
    def forward(self, x): return self.net(x)

MODELS = {
    "Baseline": BaselineNet,
    "L1_Reg": L1Net,
    "L2_Reg": L2Net,
    "Dropout": DropoutNet,
    "BatchNorm": BatchNormNet,
    "Combo (L2+DO+BN)": ComboNet
}

# --- 3. Training Loop ---
def train_model(model, name, train_loader, val_loader, epochs=EPOCHS, lr=LR):
    model.to(DEVICE)
    criterion = nn.MSELoss()
    
    # Optimizer setup differs for L2 (weight_decay) vs others
    if name == "L2_Reg":
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY_L2)
    elif name == "Combo (L2+DO+BN)":
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY_L2)
    else:
        optimizer = optim.Adam(model.parameters(), lr=lr)
    
    history = {"train_loss": [], "val_loss": []}
    
    for epoch in range(epochs):
        # Train
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            
            # Manual L1 Regularization
            if name == "L1_Reg":
                l1_norm = sum(p.abs().sum() for p in model.parameters())
                loss = loss + L1_LAMBDA * l1_norm
            
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
        
        # Validate
        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                preds = model(xb)
                loss = criterion(preds, yb)
                val_losses.append(loss.item())
        
        history["train_loss"].append(np.mean(train_losses))
        history["val_loss"].append(np.mean(val_losses))
        
        if (epoch + 1) % 50 == 0:
            print(f"  [{name}] Epoch {epoch+1}/{epochs} | Train: {history['train_loss'][-1]:.4f} | Val: {history['val_loss'][-1]:.4f}")
            
    return history, model

# --- 4. Run Experiments ---
print(f"Running on {DEVICE}...")
results = {}
models_trained = {}

for name, model_cls in MODELS.items():
    print(f"\n--- Training {name} ---")
    model = model_cls()
    hist, trained_model = train_model(model, name, train_loader, val_loader)
    results[name] = hist
    models_trained[name] = trained_model

# --- 5. Visualization ---
plt.style.use('seaborn-v0_8-whitegrid')
fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharey=True)
axes = axes.flatten()

X_tensor = torch.FloatTensor(X_full).to(DEVICE)

for idx, (name, hist) in enumerate(results.items()):
    ax = axes[idx]
    epochs_range = range(1, EPOCHS + 1)
    ax.plot(epochs_range, hist["train_loss"], label="Train Loss", alpha=0.8)
    ax.plot(epochs_range, hist["val_loss"], label="Val Loss", alpha=0.8)
    ax.set_title(name, fontsize=12)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.legend(fontsize=8)
    ax.set_ylim(0, max(1.5, max(hist["val_loss"]) * 1.2))

    # Plot prediction vs ground truth in background (small inset or separate)
    # We'll do a separate prediction plot below

plt.suptitle("Day 130: Regularization Comparison (Train vs Val Loss)", fontsize=16)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig("day130_loss_curves.png", dpi=150)
print("\nSaved loss curves to day130_loss_curves.png")

# --- 6. Qualitative Prediction Plot ---
fig2, axes2 = plt.subplots(2, 3, figsize=(18, 10), sharex=True, sharey=True)
axes2 = axes2.flatten()

for idx, (name, model) in enumerate(models_trained.items()):
    ax = axes2[idx]
    model.eval()
    with torch.no_grad():
        y_pred = model(X_tensor).cpu().numpy()
    
    ax.scatter(X_full, y_full, alpha=0.3, label="Data (Noisy)", s=10, color='gray')
    ax.plot(X_full, np.sin(X_full), label="True Function (sin)", color='black', linewidth=2)
    ax.plot(X_full, y_pred, label="Model Prediction", color='red', linewidth=2)
    ax.set_title(name)
    ax.legend(fontsize=8)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")

plt.suptitle("Day 130: Model Fits on Full Domain", fontsize=16)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig("day130_predictions.png", dpi=150)
print("Saved prediction plots to day130_predictions.png")

# --- 7. Summary Metrics ---
print("\n" + "="*60)
print("FINAL VALIDATION MSE (Lower is Better)")
print("="*60)
for name, hist in results.items():
    final_val = hist["val_loss"][-1]
    final_train = hist["train_loss"][-1]
    gap = final_val - final_train
    print(f"{name:<20} | Val: {final_val:.6f} | Train: {final_train:.6f} | Gap: {gap:.6f}")

print("\nExperiment Complete.")