import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------
SEED = 137
np.random.seed(SEED)
torch.manual_seed(SEED)

# Input: single 8x8 grayscale image with a simple pattern (vertical edge)
H, W = 8, 8
image_np = np.zeros((H, W), dtype=np.float32)
image_np[:, 4:] = 1.0  # Left half 0, right half 1 -> vertical edge at col 4

# Convert to torch tensor: (N, C, H, W)
x = torch.from_numpy(image_np).unsqueeze(0).unsqueeze(0)  # (1, 1, 8, 8)

# ------------------------------------------------------------
# Helper: Visualize 4D tensors (N, C, H, W) as a grid
# ------------------------------------------------------------
def visualize_tensor(tensor, title, cmap='viridis'):
    """Plot first batch, all channels."""
    t = tensor.detach().cpu().squeeze(0)  # (C, H, W)
    C, H, W = t.shape
    fig, axes = plt.subplots(1, C, figsize=(3*C, 3))
    if C == 1:
        axes = [axes]
    for c in range(C):
        im = axes[c].imshow(t[c], cmap=cmap, vmin=t.min(), vmax=t.max())
        axes[c].set_title(f"{title}\nCh {c} ({H}x{W})")
        axes[c].axis('off')
    plt.colorbar(im, ax=axes, shrink=0.6)
    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.show()

# ------------------------------------------------------------
# Experiment 1: Filters (Kernels) - Learnable vs Handcrafted
# ------------------------------------------------------------
print("="*60)
print("EXPERIMENT 1: Filters (Kernels)")
print("="*60)

# 1a. Handcrafted Sobel-X filter (detects vertical edges)
sobel_x = torch.tensor([[-1, 0, 1],
                        [-2, 0, 2],
                        [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3) # (out_c, in_c, kH, kW)

conv_sobel = nn.Conv2d(in_channels=1, out_channels=1, kernel_size=3, bias=False, padding=1)
conv_sobel.weight.data = sobel_x.clone()
conv_sobel.weight.requires_grad = False

out_sobel = conv_sobel(x)
print(f"Input shape:  {tuple(x.shape)}")
print(f"Sobel Kernel:\n{sobel_x.squeeze().numpy().astype(int)}")
print(f"Output shape: {tuple(out_sobel.shape)}")
print(f"Output center values:\n{out_sobel[0,0,3:5,3:5].numpy().round(2)}")
visualize_tensor(x, "Input Image")
visualize_tensor(out_sobel, "Sobel-X Output (Vertical Edge Detection)")

# 1b. Random Initialized Filter (Simulating start of training)
conv_rand = nn.Conv2d(in_channels=1, out_channels=3, kernel_size=3, bias=False, padding=1)
# Initialize with Xavier for visualization stability
nn.init.xavier_uniform_(conv_rand.weight)

out_rand = conv_rand(x)
print(f"\nRandom Filter Bank: 3 filters, 3x3")
print(f"Output shape: {tuple(out_rand.shape)} (3 feature maps)")
visualize_tensor(out_rand, "Random Filters Output (3 Feature Maps)")

# ------------------------------------------------------------
# Experiment 2: Stride
# ------------------------------------------------------------
print("\n" + "="*60)
print("EXPERIMENT 2: Stride")
print("="*60)

# Same input, same filter (Sobel), different strides
strides = [1, 2, 3]
fig, axes = plt.subplots(1, len(strides), figsize=(12, 4))

for i, s in enumerate(strides):
    conv_s = nn.Conv2d(1, 1, kernel_size=3, stride=s, padding=1, bias=False)
    conv_s.weight.data = sobel_x.clone()
    out_s = conv_s(x)
    
    print(f"Stride={s}: Input {tuple(x.shape[2:])} -> Output {tuple(out_s.shape[2:])}")
    # Formula: floor((W + 2P - K) / S) + 1
    calc_w = (W + 2*1 - 3) // s + 1
    print(f"  Calculated H/W: {calc_w} (Matches: {calc_w == out_s.shape[2]})")
    
    im = axes[i].imshow(out_s[0,0].detach().numpy(), cmap='viridis')
    axes[i].set_title(f"Stride={s} -> {tuple(out_s.shape[2:])}")
    axes[i].axis('off')

plt.suptitle("Effect of Stride on Spatial Resolution (Padding=1, Kernel=3)", fontsize=14)
plt.colorbar(im, ax=axes, shrink=0.6)
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# Experiment 3: Padding
# ------------------------------------------------------------
print("\n" + "="*60)
print("EXPERIMENT 3: Padding")
print("="*60)

# Fixed Kernel=3, Stride=1. Vary Padding.
paddings = [0, 1, 2, 3] # Valid, Same, Same+, Extended
fig, axes = plt.subplots(1, len(paddings), figsize=(14, 4))

for i, p in enumerate(paddings):
    conv_p = nn.Conv2d(1, 1, kernel_size=3, stride=1, padding=p, bias=False)
    conv_p.weight.data = sobel_x.clone()
    out_p = conv_p(x)
    
    print(f"Padding={p}: Input {tuple(x.shape[2:])} -> Output {tuple(out_p.shape[2:])}")
    calc_w = (W + 2*p - 3) // 1 + 1
    print(f"  Calculated H/W: {calc_w} (Matches: {calc_w == out_p.shape[2]})")
    
    im = axes[i].imshow(out_p[0,0].detach().numpy(), cmap='viridis')
    axes[i].set_title(f"Padding={p} -> {tuple(out_p.shape[2:])}")
    axes[i].axis('off')

plt.suptitle("Effect of Padding on Spatial Resolution (Kernel=3, Stride=1)", fontsize=14)
plt.colorbar(im, ax=axes, shrink=0.6)
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# Experiment 4: Combined Analysis - "Same" Padding Logic
# ------------------------------------------------------------
print("\n" + "="*60)
print("EXPERIMENT 4: 'Same' Padding Verification")
print("="*60)

# PyTorch 'same' padding logic (available in newer versions via padding='same' 
# but we calculate manually here for clarity)
def calc_same_padding(kernel_size, stride=1, dilation=1):
    # PyTorch ensures output_size = ceil(input_size / stride)
    # For stride=1: padding = dilation * (kernel_size - 1) // 2
    return dilation * (kernel_size - 1) // 2

for k in [3, 5, 7]:
    p = calc_same_padding(k)
    conv = nn.Conv2d(1, 1, kernel_size=k, stride=1, padding=p, bias=False)
    out = conv(x)
    status = "SAME" if out.shape[2:] == x.shape[2:] else "DIFF"
    print(f"Kernel={k}, Padding={p} -> Out={tuple(out.shape[2:])} [{status}]")

# ------------------------------------------------------------
# Experiment 5: Gradient Flow Check (Sanity Check)
# ------------------------------------------------------------
print("\n" + "="*60)
print("EXPERIMENT 5: Gradient Flow (Backprop through Conv)")
print("="*60)

conv_grad = nn.Conv2d(1, 2, kernel_size=3, stride=1, padding=1, bias=True)
# Dummy target
target = torch.randn(1, 2, 8, 8)
loss_fn = nn.MSELoss()

# Forward
pred = conv_grad(x)
loss = loss_fn(pred, target)

# Backward
loss.backward()

print(f"Loss: {loss.item():.4f}")
print(f"Weight grad norm: {conv_grad.weight.grad.norm().item():.4f}")
print(f"Bias grad norm:   {conv_grad.bias.grad.norm().item():.4f}")
print(f"Input grad norm:  {x.grad.norm().item() if x.grad is not None else 'None (leaf, requires_grad=False)'}")

# Enable grad on input to see input gradient (used in adversarial attacks / visualization)
x_req = x.clone().detach().requires_grad_(True)
pred_req = conv_grad(x_req)
loss_req = loss_fn(pred_req, target)
loss_req.backward()
print(f"Input grad (requires_grad=True) norm: {x_req.grad.norm().item():.4f}")
visualize_tensor(x_req.grad, "Gradient w.r.t Input (Saliency Map)", cmap='RdBu')

print("\n" + "="*60)
print("DAY 137 COMPLETE: Conv Layers - Filters, Stride, Padding")
print("="*60)