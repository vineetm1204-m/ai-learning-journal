import random
import math

# Day 147: LSTM Gates Mini-Experiment
# Self-contained implementation using only Python standard library

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

def tanh(x):
    return math.tanh(x)

def matvec(W, v):
    """Matrix-vector multiply: W (list of lists) * v (list)"""
    return [sum(w * vi for w, vi in zip(row, v)) for row in W]

def vec_add(*vecs):
    return [sum(vals) for vals in zip(*vecs)]

def vec_mul(v1, v2):
    return [a * b for a, b in zip(v1, v2)]

def vec_scalar(v, s):
    return [x * s for x in v]

class TinyLSTM:
    def __init__(self, input_size, hidden_size, seed=147):
        random.seed(seed)
        self.input_size = input_size
        self.hidden_size = hidden_size
        # Weights: [Wf, Wi, Wc, Wo] each (hidden x (hidden+input))
        # Biases: [bf, bi, bc, bo] each (hidden,)
        def init_matrix(rows, cols):
            return [[random.uniform(-0.1, 0.1) for _ in range(cols)] for _ in range(rows)]
        def init_vec(size):
            return [0.0 for _ in range(size)]
        
        concat_size = hidden_size + input_size
        self.Wf = init_matrix(hidden_size, concat_size)
        self.Wi = init_matrix(hidden_size, concat_size)
        self.Wc = init_matrix(hidden_size, concat_size)
        self.Wo = init_matrix(hidden_size, concat_size)
        self.bf = init_vec(hidden_size)
        self.bi = init_vec(hidden_size)
        self.bc = init_vec(hidden_size)
        self.bo = init_vec(hidden_size)
        
        self.h = [0.0] * hidden_size
        self.c = [0.0] * hidden_size
    
    def forward(self, x):
        """x: list of length input_size. Returns (h, c, gates_dict)"""
        concat = self.h + x
        
        # Forget gate: f = sigmoid(Wf * [h, x] + bf)
        f = [sigmoid(v + b) for v, b in zip(matvec(self.Wf, concat), self.bf)]
        
        # Input gate: i = sigmoid(Wi * [h, x] + bi)
        i = [sigmoid(v + b) for v, b in zip(matvec(self.Wi, concat), self.bi)]
        
        # Candidate cell: c_tilde = tanh(Wc * [h, x] + bc)
        c_tilde = [tanh(v + b) for v, b in zip(matvec(self.Wc, concat), self.bc)]
        
        # Cell state: c = f * c + i * c_tilde
        self.c = vec_add(vec_mul(f, self.c), vec_mul(i, c_tilde))
        
        # Output gate: o = sigmoid(Wo * [h, x] + bo)
        o = [sigmoid(v + b) for v, b in zip(matvec(self.Wo, concat), self.bo)]
        
        # Hidden state: h = o * tanh(c)
        self.h = vec_mul(o, [tanh(v) for v in self.c])
        
        gates = {
            'forget': f,
            'input': i,
            'candidate': c_tilde,
            'output': o,
            'cell': self.c[:],
            'hidden': self.h[:]
        }
        return self.h, self.c, gates

def print_vec(name, vec, precision=4):
    fmt = f"{{:.{precision}f}}"
    print(f"  {name}: [{', '.join(fmt.format(v) for v in vec)}]")

def run_experiment():
    print("=" * 60)
    print("DAY 147: LSTM GATES MINI-EXPERIMENT")
    print("=" * 60)
    print()
    print("Architecture: 3 input units -> 4 hidden units")
    print("Sequence: [1,0,0], [0,1,0], [0,0,1] (one-hot vectors)")
    print()
    
    lstm = TinyLSTM(input_size=3, hidden_size=4, seed=147)
    
    sequence = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
    
    for t, x in enumerate(sequence):
        print(f"--- Time step t={t} ---")
        print(f"Input x: {x}")
        h, c, gates = lstm.forward(x)
        
        print("Gate activations:")
        print_vec("Forget gate (f)", gates['forget'])
        print_vec("Input gate (i)", gates['input'])
        print_vec("Candidate (c~)", gates['candidate'])
        print_vec("Output gate (o)", gates['output'])
        print()
        print("State updates:")
        print_vec("Cell state (c)", gates['cell'])
        print_vec("Hidden state (h)", gates['hidden'])
        print()
    
    print("=" * 60)
    print("GATE INTERPRETATION:")
    print("=" * 60)
    print("""
Forget gate (f):  Controls what to discard from previous cell state.
                  f ≈ 1: keep memory; f ≈ 0: forget memory.

Input gate (i):   Controls what new information to store.
                  i ≈ 1: write new info; i ≈ 0: ignore input.

Candidate (c~):   New candidate values to potentially add to cell.

Output gate (o):  Controls what parts of cell state to expose as hidden.
                  o ≈ 1: reveal; o ≈ 0: hide.

Cell state (c):   c_t = f * c_{t-1} + i * c~  (the "conveyor belt")

Hidden state (h): h_t = o * tanh(c_t)         (filtered output)
""")
    
    # Demonstrate gate saturation effect
    print("=" * 60)
    print("GATE SATURATION DEMO (extreme inputs):")
    print("=" * 60)
    
    # Create LSTM with large weights to force saturation
    class SaturatedLSTM(TinyLSTM):
        def __init__(self):
            super().__init__(3, 4, seed=147)
            # Scale weights to force saturation
            for W in [self.Wf, self.Wi, self.Wc, self.Wo]:
                for row in W:
                    for j in range(len(row)):
                        row[j] *= 10.0
    
    sat_lstm = SaturatedLSTM()
    x = [1.0, 0.0, 0.0]
    _, _, gates = sat_lstm.forward(x)
    
    print("With large weights (saturation):")
    print_vec("Forget gate", gates['forget'])
    print_vec("Input gate", gates['input'])
    print_vec("Output gate", gates['output'])
    print()
    print("Notice gates saturate to ~0 or ~1 (binary-like behavior)")
    print("This is why LSTMs can learn to 'remember' or 'forget' cleanly.")

if __name__ == "__main__":
    run_experiment()