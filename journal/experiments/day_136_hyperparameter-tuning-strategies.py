import os
import json
import time
import random
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Callable, Any
from collections import defaultdict
import hashlib

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("PyTorch not available. Using NumPy-only implementation.")

SEED = 136
random.seed(SEED)
np.random.seed(SEED)
if TORCH_AVAILABLE:
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

@dataclass
class HyperparameterConfig:
    learning_rate: float
    batch_size: int
    hidden_dim: int
    num_layers: int
    dropout: float
    weight_decay: float
    optimizer: str
    activation: str

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> 'HyperparameterConfig':
        return cls(**d)

    def hash(self) -> str:
        s = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.md5(s.encode()).hexdigest()[:8]

@dataclass
class TrialResult:
    config: HyperparameterConfig
    train_loss: float
    val_loss: float
    val_acc: float
    train_time: float
    epoch: int
    trial_id: int

    def to_dict(self) -> Dict:
        d = asdict(self)
        d['config'] = self.config.to_dict()
        return d

class SimpleMLP(nn.Module if TORCH_AVAILABLE else object):
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, 
                 output_dim: int, dropout: float, activation: str):
        if TORCH_AVAILABLE:
            super().__init__()
            layers = []
            act_fn = nn.ReLU if activation == 'relu' else nn.Tanh
            prev_dim = input_dim
            for i in range(num_layers):
                layers.append(nn.Linear(prev_dim, hidden_dim))
                layers.append(act_fn())
                layers.append(nn.Dropout(dropout))
                prev_dim = hidden_dim
            layers.append(nn.Linear(prev_dim, output_dim))
            self.net = nn.Sequential(*layers)
        else:
            self.params = self._init_numpy_params(input_dim, hidden_dim, num_layers, output_dim)
            self.activation = activation
            self.dropout = dropout
            self.num_layers = num_layers
            self.hidden_dim = hidden_dim

    def _init_numpy_params(self, input_dim, hidden_dim, num_layers, output_dim):
        params = []
        prev_dim = input_dim
        for i in range(num_layers):
            W = np.random.randn(prev_dim, hidden_dim) * np.sqrt(2.0 / prev_dim)
            b = np.zeros(hidden_dim)
            params.append((W, b))
            prev_dim = hidden_dim
        W_out = np.random.randn(prev_dim, output_dim) * np.sqrt(2.0 / prev_dim)
        b_out = np.zeros(output_dim)
        params.append((W_out, b_out))
        return params

    def forward(self, x, training=True):
        if TORCH_AVAILABLE:
            return self.net(x)
        else:
            for i, (W, b) in enumerate(self.params[:-1]):
                x = x @ W + b
                if self.activation == 'relu':
                    x = np.maximum(0, x)
                else:
                    x = np.tanh(x)
                if training and self.dropout > 0:
                    mask = np.random.binomial(1, 1-self.dropout, x.shape) / (1-self.dropout)
                    x = x * mask
            W_out, b_out = self.params[-1]
            return x @ W_out + b_out

    def parameters(self):
        if TORCH_AVAILABLE:
            return self.net.parameters()
        else:
            flat = []
            for W, b in self.params:
                flat.append(W.flatten())
                flat.append(b.flatten())
            return np.concatenate(flat)

def generate_synthetic_data(n_samples=5000, n_features=20, n_classes=5, noise=0.1):
    np.random.seed(SEED)
    X = np.random.randn(n_samples, n_features)
    W_true = np.random.randn(n_features, n_classes)
    logits = X @ W_true
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    y = np.array([np.random.choice(n_classes, p=probs[i]) for i in range(n_samples)])
    X += noise * np.random.randn(*X.shape)
    return X.astype(np.float32), y.astype(np.int64)

def create_dataloaders(X, y, batch_size, val_split=0.2):
    n = len(X)
    indices = np.random.permutation(n)
    split = int(n * (1 - val_split))
    train_idx, val_idx = indices[:split], indices[split:]
    
    if TORCH_AVAILABLE:
        train_ds = TensorDataset(torch.from_numpy(X[train_idx]), torch.from_numpy(y[train_idx]))
        val_ds = TensorDataset(torch.from_numpy(X[val_idx]), torch.from_numpy(y[val_idx]))
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
        return train_loader, val_loader
    else:
        return (X[train_idx], y[train_idx]), (X[val_idx], y[val_idx])

def train_epoch(model, loader, criterion, optimizer, device='cpu'):
    if TORCH_AVAILABLE:
        model.train()
        total_loss = 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.size(0)
        return total_loss / len(loader.dataset)
    else:
        X, y = loader
        n = len(X)
        indices = np.random.permutation(n)
        total_loss = 0
        for i in range(0, n, 32):
            idx = indices[i:i+32]
            xb, yb = X[idx], y[idx]
            logits = model.forward(xb, training=True)
            probs = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
            loss = -np.log(probs[np.arange(len(yb)), yb] + 1e-8).mean()
            total_loss += loss * len(yb)
            
            grads = probs.copy()
            grads[np.arange(len(yb)), yb] -= 1
            grads /= len(yb)
            
            lr = 0.01
            for layer_idx in reversed(range(len(model.params))):
                W, b = model.params[layer_idx]
                if layer_idx == len(model.params) - 1:
                    x_prev = model._get_activations(xb)[layer_idx] if layer_idx > 0 else xb
                else:
                    x_prev = model._get_activations(xb)[layer_idx]
                dW = x_prev.T @ grads
                db = grads.sum(axis=0)
                W -= lr * dW
                b -= lr * db
                if layer_idx > 0:
                    grads = grads @ W.T
                    if model.activation == 'relu':
                        grads *= (x_prev > 0)
                    else:
                        grads *= (1 - np.tanh(x_prev)**2)
        return total_loss / n

def evaluate(model, loader, criterion, device='cpu'):
    if TORCH_AVAILABLE:
        model.eval()
        total_loss = 0
        correct = 0
        total = 0
        with torch.no_grad():
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                preds = model(xb)
                loss = criterion(preds, yb)
                total_loss += loss.item() * xb.size(0)
                correct += (preds.argmax(1) == yb).sum().item()
                total += yb.size(0)
        return total_loss / total, correct / total
    else:
        X, y = loader
        logits = model.forward(X, training=False)
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(len(y)), y] + 1e-8).mean()
        acc = (logits.argmax(1) == y).mean()
        return loss, acc

def run_trial(config: HyperparameterConfig, X, y, max_epochs=20, patience=5, trial_id=0) -> TrialResult:
    device = 'cuda' if TORCH_AVAILABLE and torch.cuda.is_available() else 'cpu'
    input_dim = X.shape[1]
    n_classes = len(np.unique(y))
    
    train_loader, val_loader = create_dataloaders(X, y, config.batch_size)
    
    model = SimpleMLP(input_dim, config.hidden_dim, config.num_layers, 
                      n_classes, config.dropout, config.activation)
    if TORCH_AVAILABLE:
        model = model.to(device)
    
    if TORCH_AVAILABLE:
        criterion = nn.CrossEntropyLoss()
        if config.optimizer == 'adam':
            optimizer = optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
        elif config.optimizer == 'sgd':
            optimizer = optim.SGD(model.parameters(), lr=config.learning_rate, momentum=0.9, weight_decay=config.weight_decay)
        else:
            optimizer = optim.RMSprop(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    else:
        criterion = None
        optimizer = None
    
    best_val_loss = float('inf')
    best_val_acc = 0
    best_epoch = 0
    patience_counter = 0
    start_time = time.time()
    
    for epoch in range(max_epochs):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break
    
    train_time = time.time() - start_time
    
    return TrialResult(
        config=config,
        train_loss=train_loss,
        val_loss=best_val_loss,
        val_acc=best_val_acc,
        train_time=train_time,
        epoch=best_epoch,
        trial_id=trial_id
    )

SEARCH_SPACE = {
    'learning_rate': [1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
    'batch_size': [16, 32, 64, 128],
    'hidden_dim': [32, 64, 128, 256],
    'num_layers': [1, 2, 3, 4],
    'dropout': [0.0, 0.1, 0.2, 0.3, 0.5],
    'weight_decay': [0.0, 1e-5, 1e-4, 1e-3],
    'optimizer': ['adam', 'sgd', 'rmsprop'],
    'activation': ['relu', 'tanh']
}

def sample_random_config() -> HyperparameterConfig:
    return HyperparameterConfig(
        learning_rate=random.choice(SEARCH_SPACE['learning_rate']),
        batch_size=random.choice(SEARCH_SPACE['batch_size']),
        hidden_dim=random.choice(SEARCH_SPACE['hidden_dim']),
        num_layers=random.choice(SEARCH_SPACE['num_layers']),
        dropout=random.choice(SEARCH_SPACE['dropout']),
        weight_decay=random.choice(SEARCH_SPACE['weight_decay']),
        optimizer=random.choice(SEARCH_SPACE['optimizer']),
        activation=random.choice(SEARCH_SPACE['activation'])
    )

def grid_search_configs() -> List[HyperparameterConfig]:
    configs = []
    for lr in SEARCH_SPACE['learning_rate']:
        for bs in SEARCH_SPACE['batch_size']:
            for hd in SEARCH_SPACE['hidden_dim']:
                for nl in SEARCH_SPACE['num_layers']:
                    for dr in SEARCH_SPACE['dropout']:
                        for wd in SEARCH_SPACE['weight_decay']:
                            for opt in SEARCH_SPACE['optimizer']:
                                for act in SEARCH_SPACE['activation']:
                                    configs.append(HyperparameterConfig(lr, bs, hd, nl, dr, wd, opt, act))
    return configs

class SimpleGP:
    def __init__(self, length_scale=1.0, noise=1e-3):
        self.length_scale = length_scale
        self.noise = noise
        self.X = None
        self.y = None
        self.K_inv = None
    
    def kernel(self, x1, x2):
        diff = x1 - x2
        return np.exp(-0.5 * np.sum(diff**2) / self.length_scale**2)
    
    def fit(self, X, y):
        self.X = np.array(X)
        self.y = np.array(y)
        n = len(self.X)
        K = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                K[i, j] = self.kernel(self.X[i], self.X[j])
        K += self.noise * np.eye(n)
        self.K_inv = np.linalg.inv(K)
    
    def predict(self, X_test):
        if self.X is None:
            return np.zeros(len(X_test)), np.ones(len(X_test))
        n_test = len(X_test)
        n_train = len(self.X)
        K_star = np.zeros((n_test, n_train))
        for i in range(n_test):
            for j in range(n_train):
                K_star[i, j] = self.kernel(X_test[i], self.X[j])
        mu = K_star @ self.K_inv @ self.y
        K_star_star = np.zeros((n_test, n_test))
        for i in range(n_test):
            for j in range(n_test):
                K_star_star[i, j] = self.kernel(X_test[i], X_test[j])
        var = np.diag(K_star_star - K_star @ self.K_inv @ K_star.T)
        var = np.maximum(var, 1e-6)
        return mu, var

def config_to_vector(config: HyperparameterConfig) -> np.ndarray:
    param_map = {
        'learning_rate': {1e-4:0, 3e-4:1, 1e-3:2, 3e-3:3, 1e-2:4},
        'batch_size': {16:0, 32:1, 64:2, 128:3},
        'hidden_dim': {32:0, 64:1, 128:2, 256:3},
        'num_layers': {1:0, 2:1, 3:2, 4:3},
        'dropout': {0.0:0, 0.1:1, 0.2:2, 0.3:3, 0.5:4},
        'weight_decay': {0.0:0, 1e-5:1, 1e-4:2, 1e-3:3},
        'optimizer': {'adam':0, 'sgd':1, 'rmsprop':2},
        'activation': {'relu':0, 'tanh':1}
    }
    vec = []
    for key, mapping in param_map.items():
        val = getattr(config, key)
        vec.append(mapping[val] / (len(mapping) - 1))
    return np.array(vec)

def expected_improvement(mu, sigma, best_y, xi=0.01):
    with np.errstate(divide='warn'):
        z = (best_y - mu - xi) / sigma
        ei = (best_y - mu - xi) * norm_cdf(z) + sigma * norm_pdf(z)
        ei[sigma == 0] = 0
    return ei

def norm_cdf(x):
    return 0.5 * (1 + np.erf(x / np.sqrt(2)))

def norm_pdf(x):
    return np.exp(-0.5 * x**2) / np.sqrt(2 * np.pi)

def bayesian_optimization(objective_fn, n_iterations=20, n_initial=5):
    all_configs = []
    all_scores = []
    
    for _ in range(n_initial):
        config = sample_random_config()
        score = objective_fn(config)
        all_configs.append(config)
        all_scores.append(score)
    
    gp = SimpleGP()
    
    for iteration in range(n_iterations):
        X_vec = np.array([config_to_vector(c) for c in all_configs])
        y_vec = np.array(all_scores)
        gp.fit(X_vec, y_vec)
        
        candidates = [sample_random_config() for _ in range(100)]
        X_cand = np.array([config_to_vector(c) for c in candidates])
        mu, var = gp.predict(X_cand)
        sigma = np.sqrt(var)
        best_y = max(y_vec)
        ei = expected_improvement(mu, sigma, best_y)
        
        best_idx = np.argmax(ei)
        next_config = candidates[best_idx]
        next_score = objective_fn(next_config)
        
        all_configs.append(next_config)
        all_scores.append(next_score)
        print(f"  BO Iter {iteration+1}: val_acc={next_score:.4f} (EI={ei[best_idx]:.4f})")
    
    best_idx = np.argmax(all_scores)
    return all_configs[best_idx], all_scores[best_idx], all_configs, all_scores

def run_grid_search(X, y, max_trials=50):
    print("\n=== Grid Search ===")
    configs = grid_search_configs()
    random.shuffle(configs)
    configs = configs[:max_trials]
    
    results = []
    for i, config in enumerate(configs):
        print(f"  Trial {i+1}/{len(configs)}: {config.hash()}")
        result = run_trial(config, X, y, trial_id=i)
        results.append(result)
        print(f"    val_acc={result.val_acc:.4f}, val_loss={result.val_loss:.4f}, time={result.train_time:.1f}s")
    
    best = max(results, key=lambda r: r.val_acc)
    return best, results

def run_random_search(X, y, n_trials=50):
    print("\n=== Random Search ===")
    results = []
    for i in range(n_trials):
        config = sample_random_config()
        print(f"  Trial {i+1}/{n_trials}: {config.hash()}")
        result = run_trial(config, X, y, trial_id=i)
        results.append(result)
        print(f"    val_acc={result.val_acc:.4f}, val_loss={result.val_loss:.4f}, time={result.train_time:.1f}s")
    
    best = max(results, key=lambda r: r.val_acc)
    return best, results

def run_bayesian_optimization(X, y, n_iterations=20):
    print("\n=== Bayesian Optimization ===")
    
    def objective(config):
        result = run_trial(config, X, y, trial_id=len(all_trials))
        all_trials.append(result)
        return result.val_acc
    
    all_trials = []
    best_config, best_score, all_configs, all_scores = bayesian_optimization(objective, n_iterations)
    
    best_trial = max(all_trials, key=lambda r: r.val_acc)
    return best_trial, all_trials

def analyze_results(grid_results, random_results, bo_results):
    print("\n=== Analysis ===")
    
    strategies = {
        'Grid Search': grid_results,
        'Random Search': random_results,
        'Bayesian Opt': bo_results
    }
    
    for name, results in strategies.items():
        if not results:
            continue
        accs = [r.val_acc for r in results]
        times = [r.train_time for r in results]
        print(f"\n{name}:")
        print(f"  Trials: {len(results)}")
        print(f"  Best val_acc: {max(accs):.4f}")
        print(f"  Mean val_acc: {np.mean(accs):.4f} ± {np.std(accs):.4f}")
        print(f"  Total time: {sum(times):.1f}s")
        print(f"  Avg time/trial: {np.mean(times):.1f}s")
    
    best_overall = max(
        [(max(r.val_acc for r in results), name) for name, results in strategies.items() if results],
        key=lambda x: x[0]
    )
    print(f"\nBest strategy: {best_overall[1]} with val_acc={best_overall[0]:.4f}")

def plot_results(grid_results, random_results, bo_results, save_path='day136_hpt_results.png'):
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    strategies = {
        'Grid Search': grid_results,
        'Random Search': random_results,
        'Bayesian Opt': bo_results
    }
    colors = {'Grid Search': 'blue', 'Random Search': 'green', 'Bayesian Opt': 'red'}
    
    for idx, (name, results) in enumerate(strategies.items()):
        if not results:
            continue
        color = colors[name]
        accs = [r.val_acc for r in results]
        losses = [r.val_loss for r in results]
        times = [r.train_time for r in results]
        trials = list(range(1, len(results) + 1))
        
        ax = axes[0, idx]
        ax.plot(trials, accs, 'o-', color=color, alpha=0.7, label=name)
        best_so_far = np.maximum.accumulate(accs)
        ax.plot(trials, best_so_far, '-', color=color, linewidth=2, label='Best so far')
        ax.set_xlabel('Trial')
        ax.set_ylabel('Validation Accuracy')
        ax.set_title(f'{name}: Accuracy Trajectory')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        ax = axes[1, idx]
        ax.scatter(times, accs, c=color, alpha=0.6, label=name)
        ax.set_xlabel('Training Time (s)')
        ax.set_ylabel('Validation Accuracy')
        ax.set_title(f'{name}: Accuracy vs Time')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nPlot saved to {save_path}")
    plt.close()

def plot_hyperparameter_importance(all_results, save_path='day136_hp_importance.png'):
    if not all_results:
        return
    
    param_names = ['learning_rate', 'batch_size', 'hidden_dim', 'num_layers', 
                   'dropout', 'weight_decay', 'optimizer', 'activation']
    
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()
    
    for idx, param in enumerate(param_names):
        ax = axes[idx]
        values = []
        accs = []
        for r in all_results:
            val = getattr(r.config, param)
            values.append(str(val))
            accs.append(r.val_acc)
        
        unique_vals = sorted(set(values))
        means = []
        stds = []
        for uv in unique_vals:
            mask = [v == uv for v in values]
            if sum(mask) > 0:
                means.append(np.mean([accs[i] for i, m in enumerate(mask) if m]))
                stds.append(np.std([accs[i] for i, m in enumerate(mask) if m]))
            else:
                means.append(0)
                stds.append(0)
        
        x_pos = range(len(unique_vals))
        ax.bar(x_pos, means, yerr=stds, capsize=3, alpha=0.7, color='steelblue')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(unique_vals, rotation=45, ha='right', fontsize=8)
        ax.set_ylabel('Mean Val Acc')
        ax.set_title(param)
        ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Importance plot saved to {save_path}")
    plt.close()

def save_results(grid_results, random_results, bo_results, save_path='day136_results.json'):
    data = {
        'grid_search': [r.to_dict() for r in grid_results],
        'random_search': [r.to_dict() for r in random_results],
        'bayesian_optimization': [r.to_dict() for r in bo_results],
        'metadata': {
            'seed': SEED,
            'torch_available': TORCH_AVAILABLE,
            'search_space': SEARCH_SPACE
        }
    }
    with open(save_path, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"Results saved to {save_path}")

def main():
    print("=" * 60)
    print("Day 136: Hyperparameter Tuning Strategies Mini-Experiment")
    print("=" * 60)
    
    print("\nGenerating synthetic dataset...")
    X, y = generate_synthetic_data(n_samples=3000, n_features=20, n_classes=5)
    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features, {len(np.unique(y))} classes")
    
    n_trials = 30
    bo_iterations = 15
    
    print(f"\nRunning experiments with {n_trials} trials each...")
    
    best_grid, grid_results = run_grid_search(X, y, max_trials=n_trials)
    best_random, random_results = run_random_search(X, y, n_trials=n_trials)
    best_bo, bo_results = run_bayesian_optimization(X, y, n_iterations=bo_iterations)
    
    print("\n" + "=" * 60)
    print("BEST CONFIGURATIONS")
    print("=" * 60)
    
    for name, best in [('Grid Search', best_grid), ('Random Search', best_random), ('Bayesian Opt', best_bo)]:
        print(f"\n{name}:")
        print(f"  Config: {best.config.to_dict()}")
        print(f"  Val Acc: {best.val_acc:.4f}")
        print(f"  Val Loss: {best.val_loss:.4f}")
        print(f"  Train Time: {best.train_time:.1f}s")
        print(f"  Epochs: {best.epoch}")
    
    analyze_results(grid_results, random_results, bo_results)
    
    all_results = grid_results + random_results + bo_results
    plot_results(grid_results, random_results, bo_results)
    plot_hyperparameter_importance(all_results)
    save_results(grid_results, random_results, bo_results)
    
    print("\n" + "=" * 60)
    print("Experiment Complete!")
    print("=" * 60)

if __name__ == '__main__':
    main()