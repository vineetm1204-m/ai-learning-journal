import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# Day 145: RNN Unrolled Through Time - Mini Experiment
# ============================================================
# This script implements a vanilla RNN from scratch using NumPy
# to explicitly demonstrate the "unrolling" mechanism:
# 1. Forward pass through time steps (unrolled graph construction)
# 2. Loss calculation
# 3. Backpropagation Through Time (BPTT) - gradients flow backward
#    through the unrolled chain.
# ============================================================

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------
np.random.seed(42)
INPUT_DIM = 3
HIDDEN_DIM = 5
OUTPUT_DIM = 2
SEQ_LEN = 4       # Number of time steps (unroll depth)
LR = 0.01         # Learning rate
EPOCHS = 200      # Training iterations

# ------------------------------------------------------------
# Data Generation: Simple Sequence Task (Sum of inputs)
# Target: y_t = sum(x_0 ... x_t) projected to output dim
# ------------------------------------------------------------
def generate_data(batch_size=1):
    # X: (Batch, Seq_Len, Input_Dim)
    X = np.random.randn(batch_size, SEQ_LEN, INPUT_DIM)
    # Target: Cumulative sum along time axis, projected via random weights
    proj_W = np.random.randn(INPUT_DIM, OUTPUT_DIM)
    cumsum = np.cumsum(X, axis=1)
    Y = np.einsum('bti,io->bto', cumsum, proj_W)
    return X, Y

# ------------------------------------------------------------
# RNN Cell Parameters (Shared across all time steps)
# ------------------------------------------------------------
# Weights
Wxh = np.random.randn(INPUT_DIM, HIDDEN_DIM) * 0.01  # Input -> Hidden
Whh = np.random.randn(HIDDEN_DIM, HIDDEN_DIM) * 0.01 # Hidden -> Hidden (Recurrent)
Why = np.random.randn(HIDDEN_DIM, OUTPUT_DIM) * 0.01 # Hidden -> Output

# Biases
bh = np.zeros((1, HIDDEN_DIM))
by = np.zeros((1, OUTPUT_DIM))

# ------------------------------------------------------------
# Activation & Derivatives
# ------------------------------------------------------------
def tanh(x): return np.tanh(x)
def dtanh(y): return 1.0 - y**2 # derivative using output y

# ------------------------------------------------------------
# Forward Pass (Explicit Unrolling)
# ------------------------------------------------------------
def forward_pass(X, h_prev=None):
    """
    Unrolls the RNN for SEQ_LEN steps.
    Returns:
        cache: Dictionary storing all intermediate values for BPTT
        h_final: Hidden state at last time step
        y_pred: Predictions for all time steps (Batch, Seq, Out)
    """
    batch_size = X.shape[0]
    if h_prev is None:
        h_prev = np.zeros((batch_size, HIDDEN_DIM))

    # Storage for unrolled graph
    hs = [h_prev]      # h_0, h_1, ..., h_T
    xs = []            # x_1, ..., x_T
    ys = []            # y_1, ..., y_T
    pre_acts = []      # pre-tanh activations (for gradient)

    h_t = h_prev
    for t in range(SEQ_LEN):
        x_t = X[:, t, :] # (Batch, Input)
        xs.append(x_t)

        # Affine transform
        pre_h = np.dot(x_t, Wxh) + np.dot(h_t, Whh) + bh
        pre_acts.append(pre_h)

        # Non-linearity
        h_t = tanh(pre_h)
        hs.append(h_t)

        # Output
        y_t = np.dot(h_t, Why) + by
        ys.append(y_t)

    y_pred = np.stack(ys, axis=1) # (Batch, Seq, Out)

    cache = {
        'xs': xs, 'hs': hs, 'pre_acts': pre_acts, 'ys': ys
    }
    return cache, h_t, y_pred

# ------------------------------------------------------------
# Loss Function (MSE)
# ------------------------------------------------------------
def compute_loss(y_pred, y_true):
    diff = y_pred - y_true
    loss = 0.5 * np.mean(diff**2)
    dloss_dy = diff / (y_pred.shape[0] * y_pred.shape[1]) # Normalize by Batch*Seq
    return loss, dloss_dy

# ------------------------------------------------------------
# Backpropagation Through Time (BPTT)
# ------------------------------------------------------------
def backward_pass(cache, dloss_dy, y_true):
    """
    Walks the unrolled graph BACKWARDS (t = T ... 1).
    Accumulates gradients for shared weights (Wxh, Whh, Why).
    """
    xs, hs, pre_acts, ys = cache['xs'], cache['hs'], cache['pre_acts'], cache['ys']
    batch_size = xs[0].shape[0]

    # Gradient Accumulators (Shared weights)
    dWxh, dWhh, dWhy = np.zeros_like(Wxh), np.zeros_like(Whh), np.zeros_like(Why)
    dbh, dby = np.zeros_like(bh), np.zeros_like(by)

    # Gradient flowing into hidden state from future (initially 0 at t=T+1)
    dh_next = np.zeros((batch_size, HIDDEN_DIM))

    # Iterate backwards through time
    for t in reversed(range(SEQ_LEN)):
        # 1. Output Layer Gradients (Why, by)
        h_t = hs[t+1] # h_t corresponds to output y_t
        dy_t = dloss_dy[:, t, :] # (Batch, Out)

        dWhy += np.dot(h_t.T, dy_t)
        dby += np.sum(dy_t, axis=0, keepdims=True)

        # Gradient w.r.t hidden state h_t from output layer
        dh_t = np.dot(dy_t, Why.T) + dh_next # Add gradient from next time step

        # 2. Recurrent Layer Gradients (tanh non-linearity)
        pre_h = pre_acts[t]
        dtanh_t = dtanh(tanh(pre_h)) # derivative
        dpre_h = dh_t * dtanh_t      # (Batch, Hidden)

        # Gradients for Wxh, Whh, bh
        x_t = xs[t]
        h_prev = hs[t]

        dWxh += np.dot(x_t.T, dpre_h)
        dWhh += np.dot(h_prev.T, dpre_h)
        dbh += np.sum(dpre_h, axis=0, keepdims=True)

        # 3. Pass gradient to previous time step (h_{t-1})
        dh_next = np.dot(dpre_h, Whh.T)

    # Gradient Clipping (Standard practice for RNNs)
    for grad in [dWxh, dWhh, dWhy, dbh, dby]:
        np.clip(grad, -5, 5, out=grad)

    return dWxh, dWhh, dWhy, dbh, dby

# ------------------------------------------------------------
# Parameter Update
# ------------------------------------------------------------
def update_params(dWxh, dWhh, dWhy, dbh, dby):
    global Wxh, Whh, Why, bh, by
    Wxh -= LR * dWxh
    Whh -= LR * dWhh
    Why -= LR * dWhy
    bh  -= LR * dbh
    by  -= LR * dby

# ------------------------------------------------------------
# Training Loop
# ------------------------------------------------------------
print(f"{'='*60}")
print(f"Day 145: RNN Unrolled Through Time (NumPy From Scratch)")
print(f"{'='*60}")
print(f"Sequence Length (Unroll Depth): {SEQ_LEN}")
print(f"Hidden Dim: {HIDDEN_DIM} | Input Dim: {INPUT_DIM} | Output Dim: {OUTPUT_DIM}")
print(f"{'='*60}")

loss_history = []

for epoch in range(EPOCHS):
    X, Y = generate_data(batch_size=16)
    
    # 1. Forward (Unroll)
    cache, _, y_pred = forward_pass(X)
    
    # 2. Loss
    loss, dloss_dy = compute_loss(y_pred, Y)
    loss_history.append(loss)
    
    # 3. Backward (BPTT - Unroll in Reverse)
    dWxh, dWhh, dWhy, dbh, dby = backward_pass(cache, dloss_dy, Y)
    
    # 4. Update
    update_params(dWxh, dWhh, dWhy, dbh, dby)
    
    if (epoch + 1) % 40 == 0:
        print(f"Epoch {epoch+1:3d} | Loss: {loss:.6f}")

# ------------------------------------------------------------
# Qualitative Verification: Test on a fixed sequence
# ------------------------------------------------------------
print(f"\n{'='*60}")
print("Verification: Fixed Input Sequence")
print(f"{'='*60}")

# Create a deterministic sequence
test_X = np.array([[[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]]]) # (1, 4, 3)
test_Y = np.cumsum(test_X, axis=1) @ np.random.randn(INPUT_DIM, OUTPUT_DIM) # Dummy target logic

# We just want to see the hidden state evolution (Unrolling visualization)
cache, _, preds = forward_pass(test_X)

print("\nUnrolled Hidden States (h_t) Evolution:")
print(f"{'Step':<6} | {'Input (x_t)':<25} | {'Hidden State (h_t) norm':<20} | {'Output (y_t) norm'}")
print("-" * 90)
for t in range(SEQ_LEN):
    x_val = cache['xs'][t][0]
    h_val = cache['hs'][t+1][0]
    y_val = cache['ys'][t][0]
    print(f"t={t:<2}   | {np.round(x_val, 2)} | {np.round(np.linalg.norm(h_val), 4):<20} | {np.round(np.linalg.norm(y_val), 4)}")

print(f"\nFinal Prediction Shape: {preds.shape} (Batch, Seq, Out)")
print(f"Loss Curve Final Value: {loss_history[-1]:.6f}")

# ------------------------------------------------------------
# Plotting (Optional - requires matplotlib)
# ------------------------------------------------------------
try:
    plt.figure(figsize=(8, 4))
    plt.plot(loss_history, label='Training Loss (MSE)', color='teal')
    plt.yscale('log')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (Log Scale)')
    plt.title('Day 145: RNN BPTT Convergence')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig('day145_rnn_unrolled_loss.png')
    print("\nPlot saved to 'day145_rnn_unrolled_loss.png'")
except Exception as e:
    print(f"\nPlotting skipped: {e}")

print(f"\n{'='*60}")
print("Experiment Complete: Gradients flowed backward through time.")
print(f"{'='*60}")