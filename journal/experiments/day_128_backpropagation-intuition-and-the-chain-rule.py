import math
import random

class Value:
    """Stores a scalar value and its gradient, building a computational graph for backprop."""
    def __init__(self, data, _children=(), _op='', label=''):
        self.data = data
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op
        self.label = label

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    # --- Operator Overloads (Forward Pass) ---

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')

        def _backward():
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __pow__(self, other):
        assert isinstance(other, (int, float)), "Only scalar powers supported"
        out = Value(self.data ** other, (self,), f'**{other}')

        def _backward():
            self.grad += other * (self.data ** (other - 1)) * out.grad
        out._backward = _backward
        return out

    def __rmul__(self, other): return self * other
    def __radd__(self, other): return self + other
    def __sub__(self, other): return self + (-other)
    def __neg__(self): return self * -1
    def __truediv__(self, other): return self * other**-1

    # --- Non-linearities ---

    def tanh(self):
        x = self.data
        t = (math.exp(2*x) - 1) / (math.exp(2*x) + 1)
        out = Value(t, (self,), 'tanh')

        def _backward():
            self.grad += (1 - t**2) * out.grad
        out._backward = _backward
        return out

    def relu(self):
        out = Value(max(0, self.data), (self,), 'ReLU')

        def _backward():
            self.grad += (1.0 if self.data > 0 else 0.0) * out.grad
        out._backward = _backward
        return out

    # --- Backpropagation Engine ---

    def backward(self):
        # Topological sort
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)

        # Reverse pass
        self.grad = 1.0
        for node in reversed(topo):
            node._backward()

# ==========================================
# DAY 128: BACKPROPAGATION INTUITION DEMO
# ==========================================

def numerical_gradient_check(f, inputs, eps=1e-4):
    """Verifies analytic gradients against finite differences."""
    print("\n--- Numerical Gradient Verification ---")
    for i, inp in enumerate(inputs):
        # Save original
        orig_data = inp.data
        
        # f(x + eps)
        inp.data = orig_data + eps
        f_plus = f().data
        
        # f(x - eps)
        inp.data = orig_data - eps
        f_minus = f().data
        
        # Restore
        inp.data = orig_data
        
        num_grad = (f_plus - f_minus) / (2 * eps)
        ana_grad = inp.grad
        rel_error = abs(num_grad - ana_grad) / (abs(num_grad) + abs(ana_grad) + 1e-9)
        
        status = "OK" if rel_error < 1e-3 else "MISMATCH"
        print(f"  Input {i} ('{inp.label}'): Analytic={ana_grad:.6f}, Numeric={num_grad:.6f}, RelErr={rel_error:.2e} [{status}]")

def build_expression_graph():
    """
    Constructs a specific function: L = tanh( (x * w + b) * (x - w) )
    This exercises: Mul, Add, Sub, Tanh, Chain Rule depth.
    """
    # Inputs (Leaf nodes)
    x = Value(2.0, label='x')
    w = Value(-3.0, label='w')
    b = Value(1.5, label='b')

    # Forward Pass Construction
    # Step 1: x * w
    xw = x * w; xw.label = 'xw'
    # Step 2: xw + b
    xwb = xw + b; xwb.label = 'xw+b'
    # Step 3: x - w
    x_minus_w = x - w; x_minus_w.label = 'x-w'
    # Step 4: (xw+b) * (x-w)
    prod = xwb * x_minus_w; prod.label = 'prod'
    # Step 5: tanh(prod)
    L = prod.tanh(); L.label = 'Loss (tanh)'

    return L, [x, w, b]

def print_graph_details(root):
    """Prints the computational graph structure for visualization."""
    print("--- Computational Graph Topology ---")
    topo = []
    visited = set()
    def build(v):
        if v not in visited:
            visited.add(v)
            for c in v._prev: build(c)
            topo.append(v)
    build(root)
    
    for i, v in enumerate(topo):
        children_labels = [c.label or f"Val({c.data:.2f})" for c in v._prev]
        print(f"  [{i}] {v.label or 'Node'}: {v._op} <- {children_labels} | Data: {v.data:.4f}")

def main():
    print("=" * 60)
    print("DAY 128: BACKPROPAGATION & CHAIN RULE INTUITION")
    print("=" * 60)

    # 1. Build Graph
    L, inputs = build_expression_graph()

    # 2. Inspect Graph Structure
    print_graph_details(L)

    # 3. Forward Pass (Implicit in construction)
    print(f"\n--- Forward Pass Result ---")
    print(f"Final Output L = {L.data:.6f}")

    # 4. Backward Pass (The Magic)
    print(f"\n--- Backward Pass (Chain Rule Execution) ---")
    L.backward()

    # 5. Results
    print("\n--- Computed Gradients (dL/dInput) ---")
    for v in inputs:
        print(f"  dL/d{v.label} = {v.grad:.6f}")

    # 6. Verification via Finite Differences
    # We need a lambda that re-runs the forward pass from current input values
    def forward_fn():
        return build_expression_graph()[0] # Rebuild graph with current Values
    
    numerical_gradient_check(forward_fn, inputs)

    print("\n" + "=" * 60)
    print("INTUITION SUMMARY:")
    print("1. Forward pass builds the graph (stores 'children' and 'op').")
    print("2. Topological sort ensures we visit children before parents in reverse.")
    print("3. Chain Rule: dL/dx = sum( dL/dout * dout/dx ) for all outputs 'out' of x.")
    print("4. Local derivatives (e.g., 1-tanh^2, multiplication swap) are simple.")
    print("5. Backprop stitches local derivatives via graph edges automatically.")
    print("=" * 60)

if __name__ == "__main__":
    main()