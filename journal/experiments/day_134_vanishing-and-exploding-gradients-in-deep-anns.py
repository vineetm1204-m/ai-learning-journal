import numpy as np
import matplotlib.pyplot as plt
import os

# ------------------------------------------------------------
# Activation functions and their derivatives
# ------------------------------------------------------------
def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

def sigmoid_derivative(x):
    s = sigmoid(x)
    return s * (1 - s)

def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return (x > 0).astype(float)

def tanh(x):
    return np.tanh(x)

def tanh_derivative(x):
    return 1 - np.tanh(x) ** 2

# ------------------------------------------------------------
# Simple deep MLP with manual backprop to expose layer-wise gradients
# ------------------------------------------------------------
class DeepMLP:
    def __init__(self, layer_sizes, activation='sigmoid', weight_init='standard'):
        """
        layer_sizes: list of ints, e.g., [input_dim, h1, h2, ..., output_dim]
        activation: 'sigmoid', 'tanh', or 'relu'
        weight_init: 'standard', 'xavier', 'he'
        """
        self.layer_sizes = layer_sizes
        self.num_layers = len(layer_sizes) - 1
        self.activation_name = activation
        self.weight_init = weight_init
        
        # Select activation functions
        if activation == 'sigmoid':
            self.act = sigmoid
            self.act_deriv = sigmoid_derivative
        elif activation == 'tanh':
            self.act = tanh
            self.act_deriv = tanh_derivative
        elif activation == 'relu':
            self.act = relu
            self.act_deriv = relu_derivative
        else:
            raise ValueError(f"Unknown activation: {activation}")
        
        # Initialize weights and biases
        self.weights = []
        self.biases = []
        for i in range(self.num_layers):
            fan_in = layer_sizes[i]
            fan_out = layer_sizes[i + 1]
            
            if weight_init == 'standard':
                # Standard normal initialization
                W = np.random.randn(fan_out, fan_in) * 0.1
            elif weight_init == 'xavier':
                # Xavier/Glorot initialization
                limit = np.sqrt(6 / (fan_in + fan_out))
                W = np.random.uniform(-limit, limit, (fan_out, fan_in))
            elif weight_init == 'he':
                # He initialization (for ReLU)
                W = np.random.randn(fan_out, fan_in) * np.sqrt(2 / fan_in)
            else:
                raise ValueError(f"Unknown weight_init: {weight_init}")
            
            b = np.zeros((fan_out, 1))
            self.weights.append(W)
            self.biases.append(b)
    
    def forward(self, X):
        """
        X: (input_dim, batch_size)
        Returns: output, cache (list of (Z, A) for each layer)
        """
        A = X
        cache = []
        for W, b in zip(self.weights, self.biases):
            Z = W @ A + b
            A = self.act(Z)
            cache.append((Z, A))
        return A, cache
    
    def backward(self, X, Y, cache):
        """
        Compute gradients for all layers.
        Returns: list of (dW, db) for each layer, and gradient norms per layer
        """
        m = X.shape[1]  # batch size
        grads = []
        grad_norms = []
        
        # Output layer gradient (assuming MSE loss: L = 1/2 * ||A - Y||^2)
        # dL/dA = (A - Y)
        A_out = cache[-1][1]
        dA = (A_out - Y) / m
        
        # Backprop through layers in reverse
        for l in reversed(range(self.num_layers)):
            Z, A = cache[l]
            A_prev = X if l == 0 else cache[l-1][1]
            
            # dZ = dA * g'(Z)
            dZ = dA * self.act_deriv(Z)
            
            # Gradients for this layer
            dW = dZ @ A_prev.T
            db = np.sum(dZ, axis=1, keepdims=True)
            
            # Store gradient norm (Frobenius norm of dW)
            grad_norms.append(np.linalg.norm(dW, 'fro'))
            
            grads.append((dW, db))
            
            # Propagate to previous layer
            W = self.weights[l]
            dA = W.T @ dZ
        
        # Reverse to match layer order (input -> output)
        grads.reverse()
        grad_norms.reverse()
        return grads, grad_norms

# ------------------------------------------------------------
# Experiment runner
# ------------------------------------------------------------
def run_experiment():
    # Configuration
    input_dim = 10
    hidden_dims = [64] * 10  # 10 hidden layers of 64 units
    output_dim = 1
    layer_sizes = [input_dim] + hidden_dims + [output_dim]
    batch_size = 32
    
    # Generate random data
    np.random.seed(42)
    X = np.random.randn(input_dim, batch_size)
    Y = np.random.randn(output_dim, batch_size)
    
    # Configurations to test
    configs = [
        {'activation': 'sigmoid', 'weight_init': 'standard', 'label': 'Sigmoid + Standard Init'},
        {'activation': 'sigmoid', 'weight_init': 'xavier', 'label': 'Sigmoid + Xavier Init'},
        {'activation': 'tanh', 'weight_init': 'standard', 'label': 'Tanh + Standard Init'},
        {'activation': 'tanh', 'weight_init': 'xavier', 'label': 'Tanh + Xavier Init'},
        {'activation': 'relu', 'weight_init': 'standard', 'label': 'ReLU + Standard Init'},
        {'activation': 'relu', 'weight_init': 'he', 'label': 'ReLU + He Init'},
    ]
    
    results = {}
    
    for config in configs:
        print(f"Running: {config['label']}")
        model = DeepMLP(layer_sizes, 
                        activation=config['activation'], 
                        weight_init=config['weight_init'])
        
        # Forward pass
        output, cache = model.forward(X)
        
        # Backward pass
        grads, grad_norms = model.backward(X, Y, cache)
        
        results[config['label']] = grad_norms
    
    return results, layer_sizes

# ------------------------------------------------------------
# Plotting
# ------------------------------------------------------------
def plot_results(results, layer_sizes):
    num_layers = len(layer_sizes) - 1
    layer_indices = list(range(1, num_layers + 1))  # 1-indexed for plotting
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    
    for idx, (label, grad_norms) in enumerate(results.items()):
        ax = axes[idx]
        ax.semilogy(layer_indices, grad_norms, 'o-', linewidth=2, markersize=6)
        ax.set_title(label, fontsize=12)
        ax.set_xlabel('Layer Depth (1 = closest to input)')
        ax.set_ylabel('Gradient Norm (log scale)')
        ax.grid(True, which='both', linestyle='--', alpha=0.7)
        ax.set_xticks(layer_indices)
        
        # Add reference line for vanishing/exploding
        ax.axhline(y=1e-3, color='r', linestyle=':', alpha=0.5, label='Vanishing threshold')
        ax.axhline(y=1e3, color='orange', linestyle=':', alpha=0.5, label='Exploding threshold')
        if idx == 0:
            ax.legend(fontsize=8)
    
    plt.suptitle('Day 134: Vanishing & Exploding Gradients in Deep ANNs\n'
                 'Gradient norms per layer for different activations & initializations',
                 fontsize=14, y=1.02)
    plt.tight_layout()
    
    # Save figure
    output_dir = 'day134_gradients'
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, 'gradient_norms.png'), dpi=150, bbox_inches='tight')
    print(f"\nPlot saved to {output_dir}/gradient_norms.png")
    
    # Also create a combined comparison plot
    plt.figure(figsize=(12, 7))
    for label, grad_norms in results.items():
        plt.semilogy(layer_indices, grad_norms, 'o-', linewidth=2, markersize=5, label=label)
    plt.xlabel('Layer Depth (1 = closest to input)')
    plt.ylabel('Gradient Norm (log scale)')
    plt.title('Comparison: Gradient Flow Across Configurations')
    plt.grid(True, which='both', linestyle='--', alpha=0.7)
    plt.legend(fontsize=10)
    plt.xticks(layer_indices)
    plt.axhline(y=1e-3, color='r', linestyle=':', alpha=0.5)
    plt.axhline(y=1e3, color='orange', linestyle=':', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'gradient_comparison.png'), dpi=150, bbox_inches='tight')
    print(f"Comparison plot saved to {output_dir}/gradient_comparison.png")
    
    # Print summary statistics
    print("\n=== Gradient Norm Summary (Layer 1 vs Layer 10) ===")
    for label, norms in results.items():
        ratio = norms[0] / norms[-1] if norms[-1] > 0 else float('inf')
        print(f"{label:35s} | First: {norms[0]:.2e} | Last: {norms[-1]:.2e} | Ratio (1st/last): {ratio:.2e}")

# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
if __name__ == '__main__':
    print("=" * 60)
    print("Day 134: Vanishing and Exploding Gradients Experiment")
    print("=" * 60)
    
    results, layer_sizes = run_experiment()
    plot_results(results, layer_sizes)
    
    print("\nExperiment complete. Key observations:")
    print("1. Sigmoid/Tanh with standard init: Severe vanishing gradients")
    print("2. Xavier initialization: Mitigates vanishing for sigmoid/tanh")
    print("3. ReLU with standard init: Less vanishing, but can explode if deep")
    print("4. He initialization: Best for ReLU, maintains healthy gradient flow")
    print("\nCheck the generated plots in the 'day134_gradients' directory.")