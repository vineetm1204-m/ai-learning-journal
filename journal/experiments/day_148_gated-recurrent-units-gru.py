import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

# ============================================================
# Day 148: GRU Mini-Experiment
# Self-contained demonstration of Gated Recurrent Unit mechanics
# ============================================================

# ------------------------------------------------------------
# 1. Synthetic Data: Sequence Classification (Parity Task)
# ------------------------------------------------------------
def generate_parity_data(num_samples=2000, seq_len=10):
    """Generate binary sequences with parity labels (even/odd number of 1s)."""
    X = np.random.randint(0, 2, size=(num_samples, seq_len, 1)).astype(np.float32)
    y = (X.sum(axis=1) % 2).astype(np.int64).squeeze()  # 0=even, 1=odd
    return torch.from_numpy(X), torch.from_numpy(y)

train_X, train_y = generate_parity_data(1600, seq_len=15)
test_X, test_y = generate_parity_data(400, seq_len=15)

train_loader = torch.utils.data.DataLoader(
    torch.utils.data.TensorDataset(train_X, train_y), batch_size=32, shuffle=True
)
test_loader = torch.utils.data.DataLoader(
    torch.utils.data.TensorDataset(test_X, test_y), batch_size=32, shuffle=False
)

# ------------------------------------------------------------
# 2. GRU From Scratch (Educational Implementation)
# ------------------------------------------------------------
class GRUCellFromScratch:
    """Minimal GRU cell with explicit gate computations for inspection."""
    def __init__(self, input_size, hidden_size):
        self.input_size = input_size
        self.hidden_size = hidden_size
        # Weights: [W_ir, W_iz, W_in] for input; [W_hr, W_hz, W_hn] for hidden
        # Biases: [b_ir, b_iz, b_in, b_hr, b_hz, b_hn]
        scale = np.sqrt(1.0 / hidden_size)
        self.W_ir = np.random.randn(hidden_size, input_size) * scale
        self.W_iz = np.random.randn(hidden_size, input_size) * scale
        self.W_in = np.random.randn(hidden_size, input_size) * scale
        self.W_hr = np.random.randn(hidden_size, hidden_size) * scale
        self.W_hz = np.random.randn(hidden_size, hidden_size) * scale
        self.W_hn = np.random.randn(hidden_size, hidden_size) * scale
        self.b_ir = np.zeros(hidden_size)
        self.b_iz = np.zeros(hidden_size)
        self.b_in = np.zeros(hidden_size)
        self.b_hr = np.zeros(hidden_size)
        self.b_hz = np.zeros(hidden_size)
        self.b_hn = np.zeros(hidden_size)

    def forward(self, x, h_prev):
        """
        x: (batch, input_size)
        h_prev: (batch, hidden_size)
        Returns h_next, gates_dict for visualization
        """
        # Reset gate: r = σ(W_ir x + b_ir + W_hr h + b_hr)
        r = self._sigmoid(x @ self.W_ir.T + self.b_ir + h_prev @ self.W_hr.T + self.b_hr)
        # Update gate: z = σ(W_iz x + b_iz + W_hz h + b_hz)
        z = self._sigmoid(x @ self.W_iz.T + self.b_iz + h_prev @ self.W_hz.T + self.b_hz)
        # Candidate: n = tanh(W_in x + b_in + r * (W_hn h + b_hn))
        n = np.tanh(x @ self.W_in.T + self.b_in + r * (h_prev @ self.W_hn.T + self.b_hn))
        # New hidden: h = (1 - z) * n + z * h_prev
        h_next = (1 - z) * n + z * h_prev
        gates = {'r': r, 'z': z, 'n': n}
        return h_next, gates

    @staticmethod
    def _sigmoid(x):
        return 1 / (1 + np.exp(-np.clip(x, -15, 15)))

class GRUScratchModel:
    """Wrapper to run multi-layer GRU from scratch on sequences."""
    def __init__(self, input_size, hidden_size, num_layers=1, num_classes=2):
        self.layers = [GRUCellFromScratch(input_size if i == 0 else hidden_size, hidden_size)
                       for i in range(num_layers)]
        self.fc_w = np.random.randn(num_classes, hidden_size) * 0.01
        self.fc_b = np.zeros(num_classes)
        self.hidden_size = hidden_size
        self.num_layers = num_layers

    def forward(self, x_seq):
        """
        x_seq: (seq_len, batch, input_size) numpy array
        Returns logits (batch, num_classes), final hidden states, all gates
        """
        seq_len, batch, _ = x_seq.shape
        h_states = [np.zeros((batch, self.hidden_size)) for _ in range(self.num_layers)]
        all_gates = [[] for _ in range(self.num_layers)]

        for t in range(seq_len):
            x_t = x_seq[t]
            for layer_idx, cell in enumerate(self.layers):
                h_prev = h_states[layer_idx]
                h_next, gates = cell.forward(x_t, h_prev)
                h_states[layer_idx] = h_next
                all_gates[layer_idx].append(gates)
                x_t = h_next  # output of this layer is input to next

        # Final hidden of last layer -> logits
        logits = h_states[-1] @ self.fc_w.T + self.fc_b
        return logits, h_states, all_gates

# ------------------------------------------------------------
# 3. PyTorch GRU Baseline (for comparison)
# ------------------------------------------------------------
class GRUTorch(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1, num_classes=2):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=False)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # x: (seq_len, batch, input_size)
        out, h_n = self.gru(x)
        logits = self.fc(out[-1])  # last time step
        return logits

# ------------------------------------------------------------
# 4. Training & Evaluation Utilities
# ------------------------------------------------------------
def train_torch_model(model, loader, epochs=10, lr=0.01):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    model.train()
    history = []
    for epoch in range(epochs):
        total_loss, correct, total = 0, 0, 0
        for xb, yb in loader:
            xb = xb.permute(1, 0, 2)  # (batch, seq, feat) -> (seq, batch, feat)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.size(1)
            pred = logits.argmax(dim=1)
            correct += (pred == yb).sum().item()
            total += yb.size(0)
        acc = correct / total
        history.append((total_loss / total, acc))
        print(f"[Torch GRU] Epoch {epoch+1:2d} | Loss: {history[-1][0]:.4f} | Acc: {acc:.4f}")
    return history

def evaluate_torch(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.permute(1, 0, 2)
            logits = model(xb)
            pred = logits.argmax(dim=1)
            correct += (pred == yb).sum().item()
            total += yb.size(0)
    return correct / total

# ------------------------------------------------------------
# 5. Gate Visualization Helper
# ------------------------------------------------------------
def plot_gate_statistics(gates_per_layer, layer_idx=0, title="GRU Gate Activations"):
    """Plot mean gate values across time steps for a given layer."""
    gates = gates_per_layer[layer_idx]
    seq_len = len(gates)
    r_means = [g['r'].mean() for g in gates]
    z_means = [g['z'].mean() for g in gates]
    n_means = [g['n'].mean() for g in gates]

    plt.figure(figsize=(10, 4))
    plt.plot(r_means, label='Reset gate (r) mean', marker='o')
    plt.plot(z_means, label='Update gate (z) mean', marker='s')
    plt.plot(n_means, label='Candidate (n) mean', marker='^')
    plt.xlabel('Time Step')
    plt.ylabel('Mean Activation')
    plt.title(f'{title} - Layer {layer_idx}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

# ------------------------------------------------------------
# 6. Main Experiment
# ------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("Day 148: GRU Mini-Experiment")
    print("Task: Sequence Parity Classification (seq_len=15)")
    print("=" * 60)

    # Hyperparameters
    INPUT_SIZE = 1
    HIDDEN_SIZE = 32
    NUM_LAYERS = 1
    NUM_CLASSES = 2
    EPOCHS = 15

    # --------------------------------------------------------
    # A. Train PyTorch GRU (Reference)
    # --------------------------------------------------------
    print("\n[1] Training PyTorch GRU Baseline...")
    torch_model = GRUTorch(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, NUM_CLASSES)
    torch_history = train_torch_model(torch_model, train_loader, epochs=EPOCHS, lr=0.01)
    torch_test_acc = evaluate_torch(torch_model, test_loader)
    print(f"    -> Test Accuracy: {torch_test_acc:.4f}")

    # --------------------------------------------------------
    # B. Inspect Trained PyTorch GRU Gates (via hooks)
    # --------------------------------------------------------
    print("\n[2] Inspecting PyTorch GRU Gate Activations on Test Sample...")
    torch_model.eval()
    sample_x, sample_y = next(iter(test_loader))
    sample_x = sample_x[:8].permute(1, 0, 2)  # (seq, batch, feat)

    # Register forward hook to capture gates
    captured_gates = []
    def hook_fn(module, input, output):
        # output is (out, h_n) for GRU; we need internal gates.
        # PyTorch GRU doesn't expose gates directly, so we skip for brevity.
        pass

    # Instead, run our from-scratch GRU with random weights to show gate dynamics
    print("    (PyTorch GRU gates not directly accessible; using scratch GRU for visualization)")

    # --------------------------------------------------------
    # C. Run From-Scratch GRU (Untrained) to Visualize Gate Flow
    # --------------------------------------------------------
    print("\n[3] Running From-Scratch GRU (Random Weights) for Gate Visualization...")
    scratch_model = GRUScratchModel(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, NUM_CLASSES)
    sample_np = sample_x.numpy()  # (seq, batch, feat)
    logits_np, h_final, all_gates = scratch_model.forward(sample_np)
    preds = logits_np.argmax(axis=1)
    print(f"    Sample predictions (random weights): {preds}")
    print(f"    True labels:                          {sample_y[:8].numpy()}")

    # Plot gate statistics for first layer
    plot_gate_statistics(all_gates, layer_idx=0, title="Untrained GRU Gate Dynamics")

    # --------------------------------------------------------
    # D. Summary
    # --------------------------------------------------------
    print("\n" + "=" * 60)
    print("EXPERIMENT SUMMARY")
    print("=" * 60)
    print(f"PyTorch GRU Test Accuracy: {torch_test_acc:.4f}")
    print(f"Hidden Size: {HIDDEN_SIZE}, Layers: {NUM_LAYERS}")
    print("\nKey GRU Concepts Demonstrated:")
    print("  - Reset gate (r): Controls how much past hidden state to forget")
    print("  - Update gate (z): Controls how much new candidate to adopt")
    print("  - Candidate (n): New hidden state proposal (tanh)")
    print("  - h_t = (1 - z) * n + z * h_{t-1}: Interpolation between old and new")
    print("\nNote: From-scratch GRU uses random weights; no backprop implemented.")
    print("      This cell focuses on forward-pass gate mechanics visualization.")
    print("=" * 60)