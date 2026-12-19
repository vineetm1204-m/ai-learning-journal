import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

class SimpleRNN:
    def __init__(self, input_size, hidden_size, output_size):
        self.hidden_size = hidden_size
        self.Wxh = np.random.randn(hidden_size, input_size) * 0.01
        self.Whh = np.random.randn(hidden_size, hidden_size) * 0.01
        self.Why = np.random.randn(output_size, hidden_size) * 0.01
        self.bh = np.zeros((hidden_size, 1))
        self.by = np.zeros((output_size, 1))
    
    def forward(self, inputs, h_prev):
        xs, hs, ys, ps = {}, {}, {}, {}
        hs[-1] = np.copy(h_prev)
        loss = 0
        for t, x in enumerate(inputs):
            xs[t] = x
            hs[t] = np.tanh(np.dot(self.Wxh, xs[t]) + np.dot(self.Whh, hs[t-1]) + self.bh)
            ys[t] = np.dot(self.Why, hs[t]) + self.by
            ps[t] = np.exp(ys[t]) / np.sum(np.exp(ys[t]))
            loss += -np.log(ps[t][targets[t], 0])
        return loss, ps, hs, xs
    
    def backward(self, inputs, targets, hs, ps, xs):
        dWxh, dWhh, dWhy = np.zeros_like(self.Wxh), np.zeros_like(self.Whh), np.zeros_like(self.Why)
        dbh, dby = np.zeros_like(self.bh), np.zeros_like(self.by)
        dh_next = np.zeros_like(hs[0])
        
        grad_norms = []
        
        for t in reversed(range(len(inputs))):
            dy = np.copy(ps[t])
            dy[targets[t]] -= 1
            dWhy += np.dot(dy, hs[t].T)
            dby += dy
            dh = np.dot(self.Why.T, dy) + dh_next
            dh_raw = (1 - hs[t] * hs[t]) * dh
            dbh += dh_raw
            dWxh += np.dot(dh_raw, xs[t].T)
            dWhh += np.dot(dh_raw, hs[t-1].T)
            dh_next = np.dot(self.Whh.T, dh_raw)
            
            grad_norms.append(np.linalg.norm(dh_raw))
        
        for dparam in [dWxh, dWhh, dWhy, dbh, dby]:
            np.clip(dparam, -5, 5, out=dparam)
        
        return dWxh, dWhh, dWhy, dbh, dby, grad_norms[::-1]
    
    def update(self, dWxh, dWhh, dWhy, dbh, dby, lr):
        for param, dparam in zip([self.Wxh, self.Whh, self.Why, self.bh, self.by],
                                  [dWxh, dWhh, dWhy, dbh, dby]):
            param -= lr * dparam

def generate_data(seq_len, vocab_size, num_samples):
    data = []
    for _ in range(num_samples):
        seq = np.random.randint(0, vocab_size, seq_len)
        target = np.roll(seq, -1)
        target[-1] = np.random.randint(0, vocab_size)
        data.append((seq, target))
    return data

def one_hot(idx, vocab_size):
    v = np.zeros((vocab_size, 1))
    v[idx] = 1
    return v

vocab_size = 10
hidden_size = 32
seq_len = 20
num_samples = 500
lr = 0.01
epochs = 30

train_data = generate_data(seq_len, vocab_size, num_samples)
rnn = SimpleRNN(vocab_size, hidden_size, vocab_size)

losses = []
grad_flow_history = []

print("Training RNN with BPTT...")
for epoch in range(epochs):
    epoch_loss = 0
    for seq, target in train_data:
        inputs = [one_hot(x, vocab_size) for x in seq]
        targets = target.tolist()
        h_prev = np.zeros((hidden_size, 1))
        
        loss, ps, hs, xs = rnn.forward(inputs, h_prev)
        epoch_loss += loss
        
        dWxh, dWhh, dWhy, dbh, dby, grad_norms = rnn.backward(inputs, targets, hs, ps, xs)
        rnn.update(dWxh, dWhh, dWhy, dbh, dby, lr)
        
        grad_flow_history.append(grad_norms)
    
    losses.append(epoch_loss / num_samples)
    if (epoch + 1) % 5 == 0:
        print(f"Epoch {epoch+1}/{epochs}, Loss: {losses[-1]:.4f}")

print("\nAnalyzing gradient flow through time...")
avg_grad_norms = np.mean(grad_flow_history[-100:], axis=0)
time_steps = np.arange(seq_len)

plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.plot(losses)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Loss (BPTT)')
plt.grid(True, alpha=0.3)

plt.subplot(1, 3, 2)
plt.plot(time_steps, avg_grad_norms, 'o-', color='orange')
plt.xlabel('Time Step (0 = earliest)')
plt.ylabel('Avg Gradient Norm')
plt.title('Gradient Flow Through Time')
plt.grid(True, alpha=0.3)

plt.subplot(1, 3, 3)
plt.semilogy(time_steps, avg_grad_norms, 'o-', color='red')
plt.xlabel('Time Step')
plt.ylabel('Log Gradient Norm')
plt.title('Log Scale: Vanishing Gradient Check')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('bptt_analysis.png', dpi=150)
print("Saved analysis to bptt_analysis.png")

print("\n--- Truncated BPTT Comparison ---")
def train_truncated(rnn, data, truncate_len, lr, steps=1000):
    h = np.zeros((hidden_size, 1))
    losses = []
    for step in range(steps):
        seq, target = data[step % len(data)]
        inputs = [one_hot(x, vocab_size) for x in seq]
        targets = target.tolist()
        
        total_loss = 0
        for t in range(0, seq_len, truncate_len):
            chunk_inputs = inputs[t:t+truncate_len]
            chunk_targets = targets[t:t+truncate_len]
            
            loss, ps, hs, xs = rnn.forward(chunk_inputs, h)
            total_loss += loss
            
            dWxh, dWhh, dWhy, dbh, dby, _ = rnn.backward(chunk_inputs, chunk_targets, hs, ps, xs)
            rnn.update(dWxh, dWhh, dWhy, dbh, dby, lr)
            
            h = hs[len(chunk_inputs)-1]
        
        losses.append(total_loss)
    return losses

rnn_full = SimpleRNN(vocab_size, hidden_size, vocab_size)
rnn_trunc5 = SimpleRNN(vocab_size, hidden_size, vocab_size)
rnn_trunc2 = SimpleRNN(vocab_size, hidden_size, vocab_size)

loss_full = train_truncated(rnn_full, train_data, seq_len, lr, 500)
loss_trunc5 = train_truncated(rnn_trunc5, train_data, 5, lr, 500)
loss_trunc2 = train_truncated(rnn_trunc2, train_data, 2, lr, 500)

plt.figure(figsize=(8, 4))
plt.plot(loss_full, label='Full BPTT (T=20)', alpha=0.8)
plt.plot(loss_trunc5, label='Truncated BPTT (T=5)', alpha=0.8)
plt.plot(loss_trunc2, label='Truncated BPTT (T=2)', alpha=0.8)
plt.xlabel('Iteration')
plt.ylabel('Loss')
plt.title('Full vs Truncated BPTT')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('bptt_truncated_comparison.png', dpi=150)
print("Saved comparison to bptt_truncated_comparison.png")

print("\nDay 146 Complete: BPTT mechanics demonstrated.")
print("- Gradient flow visualization shows vanishing gradient problem")
print("- Truncated BPTT trades off long-range dependencies for stability")