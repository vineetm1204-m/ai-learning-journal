import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
import math

# ============================================================
# Configuration
# ============================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 139
torch.manual_seed(SEED)
np.random.seed(SEED)

# ============================================================
# 1. Model Definition: Simple Hierarchical CNN
# ============================================================
class HierarchicalCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # Layer 1: Low-level features (edges, colors) -> RF 3x3
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False)
        # Layer 2: Mid-level features (textures, simple shapes) -> RF 5x5
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False)
        self.pool1 = nn.MaxPool2d(2, 2) # Stride 2 doubles RF growth rate
        # Layer 3: High-level features (object parts) -> RF 12x12
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False)
        # Layer 4: Semantic features (objects) -> RF 26x26
        self.conv4 = nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False)
        self.pool2 = nn.MaxPool2d(2, 2)
        
        # Initialize weights to identity-ish (center pixel=1) for clear RF visualization
        self._init_center_weights()

    def _init_center_weights(self):
        with torch.no_grad():
            for m in self.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.zeros_(m.weight)
                    c_out, c_in, kh, kw = m.weight.shape
                    center_h, center_w = kh // 2, kw // 2
                    # Set center tap to 1.0 for input channel 0, output channel 0
                    # This makes the receptive field tracking deterministic
                    m.weight[0, 0, center_h, center_w] = 1.0

    def forward(self, x, return_features=False):
        feats = {}
        x = F.relu(self.conv1(x)); feats['conv1'] = x
        x = F.relu(self.conv2(x)); feats['conv2'] = x
        x = self.pool1(x); feats['pool1'] = x
        x = F.relu(self.conv3(x)); feats['conv3'] = x
        x = F.relu(self.conv4(x)); feats['conv4'] = x
        x = self.pool2(x); feats['pool2'] = x
        return (x, feats) if return_features else x

# ============================================================
# 2. Receptive Field Mathematics
# ============================================================
def compute_receptive_field(layers_config, input_size=32):
    """
    layers_config: list of dicts {'type': 'conv'/'pool', 'k': kernel, 's': stride, 'p': padding}
    Returns: list of (rf_size, jump, start_offset) per layer
    """
    rf = 1      # Receptive field size
    jump = 1    # Stride (jump) in input pixels
    start = 0.5 # Center coordinate of receptive field (0-indexed)
    
    history = [(rf, jump, start)]
    
    for layer in layers_config:
        k = layer['k']
        s = layer['s']
        p = layer['p']
        
        # Update start position (center of RF in input space)
        # start_out = start_in + ((k-1)/2 - p) * jump_in
        start = start + ((k - 1) / 2 - p) * jump
        
        # Update jump (effective stride)
        jump = jump * s
        
        # Update RF size
        # rf_out = rf_in + (k - 1) * jump_in
        rf = rf + (k - 1) * (jump // s) # jump before update was jump/s
        
        history.append((rf, jump, start))
        
    return history

# ============================================================
# 3. Visualization Utilities
# ============================================================
def plot_feature_hierarchy(input_img, features, rf_history, layer_names):
    n_layers = len(layer_names) + 1 # +1 for input
    fig, axes = plt.subplots(2, n_layers, figsize=(3 * n_layers, 6))
    fig.suptitle(f"Day 139: CNN Receptive Field & Spatial Hierarchy (Input: {input_img.shape[-1]}px)", fontsize=14)

    # Row 0: Feature Maps (Channel 0)
    # Input
    ax = axes[0, 0]
    ax.imshow(input_img[0].permute(1, 2, 0).cpu().numpy())
    ax.set_title(f"Input\nRGB")
    ax.axis('off')

    for i, name in enumerate(layer_names):
        ax = axes[0, i+1]
        feat = features[name][0, 0].detach().cpu().numpy() # Batch 0, Channel 0
        rf_size = rf_history[i+1][0]
        ax.imshow(feat, cmap='viridis')
        ax.set_title(f"{name}\nCh 0 | RF: {rf_size:.0f}x{rf_size:.0f}")
        ax.axis('off')

    # Row 1: Receptive Field Growth Diagram
    ax = axes[1, 0]
    ax.axis('off')
    ax.text(0.5, 0.5, "Theoretical\nReceptive Field\nGrowth", ha='center', va='center', fontsize=10, transform=ax.transAxes)

    rf_sizes = [h[0] for h in rf_history]
    jumps = [h[1] for h in rf_history]
    layers_idx = list(range(len(rf_sizes)))
    labels = ['Input'] + layer_names

    ax = axes[1, 1]
    ax.plot(layers_idx, rf_sizes, 'o-', label='RF Size', color='tab:blue')
    ax.set_ylabel("Receptive Field (pixels)", color='tab:blue')
    ax.tick_params(axis='y', labelcolor='tab:blue')
    ax.set_xticks(layers_idx)
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_title("RF Size vs Depth")
    ax.grid(True, alpha=0.3)

    ax2 = ax.twinx()
    ax2.plot(layers_idx, jumps, 's--', label='Jump (Stride)', color='tab:red')
    ax2.set_ylabel("Effective Stride (Jump)", color='tab:red')
    ax2.tick_params(axis='y', labelcolor='tab:red')
    
    # Annotate values
    for i, (rf, j) in enumerate(zip(rf_sizes, jumps)):
        ax.annotate(f"{rf:.0f}", (i, rf), textcoords="offset points", xytext=(0,10), ha='center', fontsize=8, color='tab:blue')
        ax2.annotate(f"{j:.0f}", (i, j), textcoords="offset points", xytext=(0,-15), ha='center', fontsize=8, color='tab:red')

    # Hide unused subplots if any
    for i in range(2, n_layers):
        axes[1, i].axis('off')

    plt.tight_layout()
    plt.savefig("day139_rf_hierarchy.png", dpi=150, bbox_inches='tight')
    print("Saved visualization to day139_rf_hierarchy.png")
    plt.close()

def print_rf_table(rf_history, layer_names):
    print("\n" + "="*60)
    print(f"{'Layer':<10} | {'Kernel':<6} | {'Stride':<6} | {'Pad':<4} | {'RF Size':<8} | {'Jump':<6} | {'Center Offset'}")
    print("-"*60)
    # Config used for calculation
    configs = [
        {'k':3, 's':1, 'p':1}, # conv1
        {'k':3, 's':1, 'p':1}, # conv2
        {'k':2, 's':2, 'p':0}, # pool1
        {'k':3, 's':1, 'p':1}, # conv3
        {'k':3, 's':1, 'p':1}, # conv4
        {'k':2, 's':2, 'p':0}, # pool2
    ]
    print(f"{'Input':<10} | {'-':<6} | {'-':<6} | {'-':<4} | {rf_history[0][0]:<8.1f} | {rf_history[0][1]:<6.1f} | {rf_history[0][2]:.1f}")
    for i, (name, cfg) in enumerate(zip(layer_names, configs)):
        rf, j, st = rf_history[i+1]
        print(f"{name:<10} | {cfg['k']:<6} | {cfg['s']:<6} | {cfg['p']:<4} | {rf:<8.1f} | {j:<6.1f} | {st:.1f}")
    print("="*60)

# ============================================================
# 4. Main Experiment Execution
# ============================================================
def run_experiment():
    print(f"Device: {DEVICE}")
    print("Initializing Model...")
    model = HierarchicalCNN().to(DEVICE).eval()

    # Synthetic Input: Single white pixel in center (Impulse Response) 
    # This visualizes the "Effective Receptive Field" (ERF) / Gradient flow path
    H, W = 64, 64
    input_img = torch.zeros(1, 3, H, W, device=DEVICE)
    input_img[0, :, H//2, W//2] = 1.0 # White dot at center

    # Alternative: Natural-ish noise pattern to see feature hierarchy
    # input_img = torch.randn(1, 3, H, W, device=DEVICE)

    print("Forward Pass...")
    with torch.no_grad():
        output, features = model(input_img, return_features=True)

    # Layer names in order
    layer_names = ['conv1', 'conv2', 'pool1', 'conv3', 'conv4', 'pool2']

    # Compute Theoretical RF
    layer_configs = [
        {'type': 'conv', 'k': 3, 's': 1, 'p': 1},
        {'type': 'conv', 'k': 3, 's': 1, 'p': 1},
        {'type': 'pool', 'k': 2, 's': 2, 'p': 0},
        {'type': 'conv', 'k': 3, 's': 1, 'p': 1},
        {'type': 'conv', 'k': 3, 's': 1, 'p': 1},
        {'type': 'pool', 'k': 2, 's': 2, 'p': 0},
    ]
    rf_history = compute_receptive_field(layer_configs, input_size=H)

    # Print Table
    print_rf_table(rf_history, layer_names)

    # Visualize
    # Move input to CPU for plotting
    plot_feature_hierarchy(input_img.cpu(), {k: v.cpu() for k, v in features.items()}, rf_history, layer_names)

    # Spatial Hierarchy Analysis: Spatial Resolution Decay
    print("\nSpatial Resolution Decay (Hierarchy):")
    print(f"{'Layer':<10} | {'Shape (HxW)':<15} | {'Reduction Factor'}")
    print("-"*50)
    print(f"{'Input':<10} | {f'{H}x{W}':<15} | 1.0x")
    current_h, current_w = H, W
    for name in layer_names:
        feat = features[name]
        h, w = feat.shape[2], feat.shape[3]
        factor = (H / h) if h > 0 else float('inf')
        print(f"{name:<10} | {f'{h}x{w}':<15} | {factor:.1f}x")
        current_h, current_w = h, w

    print("\nExperiment Complete.")

if __name__ == "__main__":
    run_experiment()