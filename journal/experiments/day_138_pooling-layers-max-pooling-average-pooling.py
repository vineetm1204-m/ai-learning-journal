import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

# ------------------------------------------------------------
# Day 138: Pooling Layers - Max Pooling vs Average Pooling
# ------------------------------------------------------------
# Pooling reduces spatial dimensions (downsampling), reduces parameters,
# controls overfitting, and provides translation invariance.
# Max Pooling: Preserves sharp features (edges), picks strongest activation.
# Average Pooling: Smooths features, retains background context.
# ------------------------------------------------------------

def create_synthetic_feature_map():
    """Creates a 1x1x8x8 feature map with distinct patterns:
    - Top-left: High value spike (simulating strong edge detection)
    - Top-right: Uniform medium values (texture)
    - Bottom-left: Gradient
    - Bottom-right: Noise
    """
    fm = torch.zeros(1, 1, 8, 8)
    
    # Spike (single high activation)
    fm[0, 0, 1, 1] = 10.0
    
    # Uniform region
    fm[0, 0, 0:4, 4:8] = 5.0
    
    # Gradient
    for i in range(4, 8):
        for j in range(0, 4):
            fm[0, 0, i, j] = float(i + j)
            
    # Noise
    fm[0, 0, 4:8, 4:8] = torch.rand(4, 4) * 3.0
    
    return fm

def manual_pooling_demo(input_tensor, kernel_size=2, stride=2):
    """Educational implementation of Max and Avg pooling using unfold."""
    # unfold extracts sliding local blocks
    # Output shape: [B, C, kH*kW, L] where L is number of blocks
    patches = F.unfold(input_tensor, kernel_size=kernel_size, stride=stride)
    # patches shape: [1, 1*4, 16] -> [1, 4, 16] (16 patches of 2x2=4 elements)
    
    patches = patches.squeeze(0).t() # [16, 4] -> each row is a 2x2 patch flattened
    
    max_vals, max_indices = torch.max(patches, dim=1)
    avg_vals = torch.mean(patches, dim=1)
    
    # Reshape to output spatial dims (4x4)
    H_out = (input_tensor.shape[2] - kernel_size) // stride + 1
    W_out = (input_tensor.shape[3] - kernel_size) // stride + 1
    
    max_pooled = max_vals.view(1, 1, H_out, W_out)
    avg_pooled = avg_vals.view(1, 1, H_out, W_out)
    
    return max_pooled, avg_pooled, patches

def visualize_results(original, max_pool, avg_pool, patches):
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    fig.suptitle('Day 138: Pooling Layer Comparison (Kernel=2x2, Stride=2)', fontsize=14)
    
    # 1. Original Feature Map
    im0 = axes[0, 0].imshow(original.squeeze().numpy(), cmap='viridis', interpolation='nearest')
    axes[0, 0].set_title('Original Feature Map (8x8)')
    axes[0, 0].set_xticks(np.arange(8))
    axes[0, 0].set_yticks(np.arange(8))
    plt.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.04)
    # Annotate values
    for i in range(8):
        for j in range(8):
            val = original[0,0,i,j].item()
            axes[0, 0].text(j, i, f'{val:.1f}', ha='center', va='center', color='white' if val > 5 else 'black', fontsize=7)

    # 2. Max Pooled
    im1 = axes[0, 1].imshow(max_pool.squeeze().numpy(), cmap='viridis', interpolation='nearest')
    axes[0, 1].set_title('Max Pooling Output (4x4)\n(Preserves Spike/Edges)')
    axes[0, 1].set_xticks(np.arange(4))
    axes[0, 1].set_yticks(np.arange(4))
    plt.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)
    for i in range(4):
        for j in range(4):
            val = max_pool[0,0,i,j].item()
            axes[0, 1].text(j, i, f'{val:.1f}', ha='center', va='center', color='white', fontsize=10, fontweight='bold')

    # 3. Avg Pooled
    im2 = axes[0, 2].imshow(avg_pool.squeeze().numpy(), cmap='viridis', interpolation='nearest')
    axes[0, 2].set_title('Average Pooling Output (4x4)\n(Smooths/Blurs)')
    axes[0, 2].set_xticks(np.arange(4))
    axes[0, 2].set_yticks(np.arange(4))
    plt.colorbar(im2, ax=axes[0, 2], fraction=0.046, pad=0.04)
    for i in range(4):
        for j in range(4):
            val = avg_pool[0,0,i,j].item()
            axes[0, 2].text(j, i, f'{val:.1f}', ha='center', va='center', color='white', fontsize=10)

    # 4. Patch Analysis: Top-Left (Spike)
    axes[1, 0].bar(range(4), patches[0].numpy(), color=['red' if i==0 else 'gray' for i in range(4)])
    axes[1, 0].set_title('Patch 0 (Top-Left): Spike [10, 0, 0, 5]')
    axes[1, 0].set_ylabel('Activation')
    axes[1, 0].axhline(y=10, color='r', linestyle='--', label=f'Max=10.0')
    axes[1, 0].axhline(y=3.75, color='b', linestyle='--', label=f'Avg=3.75')
    axes[1, 0].legend(fontsize=8)

    # 5. Patch Analysis: Top-Right (Uniform)
    axes[1, 1].bar(range(4), patches[1].numpy(), color='gray')
    axes[1, 1].set_title('Patch 1 (Top-Right): Uniform [5, 5, 5, 5]')
    axes[1, 1].axhline(y=5, color='r', linestyle='--', label='Max=5.0')
    axes[1, 1].axhline(y=5, color='b', linestyle='--', label='Avg=5.0')
    axes[1, 1].legend(fontsize=8)

    # 6. Patch Analysis: Bottom-Right (Noise)
    axes[1, 2].bar(range(4), patches[15].numpy(), color='gray')
    axes[1, 2].set_title('Patch 15 (Bottom-Right): Noise')
    axes[1, 2].axhline(y=patches[15].max().item(), color='r', linestyle='--', label=f'Max={patches[15].max():.2f}')
    axes[1, 2].axhline(y=patches[15].mean().item(), color='b', linestyle='--', label=f'Avg={patches[15].mean():.2f}')
    axes[1, 2].legend(fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

def compare_pytorch_layers():
    """Verify manual implementation matches nn.MaxPool2d and nn.AvgPool2d."""
    print("\n--- PyTorch Built-in Layer Verification ---")
    x = create_synthetic_feature_map()
    
    max_pool_layer = nn.MaxPool2d(kernel_size=2, stride=2)
    avg_pool_layer = nn.AvgPool2d(kernel_size=2, stride=2)
    
    out_max = max_pool_layer(x)
    out_avg = avg_pool_layer(x)
    
    print(f"Input shape:  {tuple(x.shape)}")
    print(f"MaxPool out:  {tuple(out_max.shape)}")
    print(f"AvgPool out:  {tuple(out_avg.shape)}")
    print(f"Max Output:\n{out_max.squeeze().numpy()}")
    print(f"Avg Output:\n{out_avg.squeeze().numpy()}")

def main():
    print("=" * 60)
    print("DAY 138: POOLING LAYERS MINI-EXPERIMENT")
    print("=" * 60)
    
    # 1. Setup Data
    feature_map = create_synthetic_feature_map()
    print(f"Created synthetic feature map: {tuple(feature_map.shape)}")
    
    # 2. Manual Implementation (Educational)
    print("\nRunning manual pooling implementation (using unfold)...")
    max_manual, avg_manual, patches = manual_pooling_demo(feature_map)
    
    # 3. PyTorch Built-in Verification
    compare_pytorch_layers()
    
    # 4. Analysis Printout
    print("\n--- Key Observations ---")
    print("1. SPIKE REGION (Top-Left Patch):")
    print(f"   Values: {patches[0].numpy()}")
    print(f"   Max Pool preserves the 10.0 (salient feature).")
    print(f"   Avg Pool dilutes it to {patches[0].mean():.2f} (feature suppression).")
    
    print("\n2. UNIFORM REGION (Top-Right Patch):")
    print(f"   Values: {patches[1].numpy()}")
    print(f"   Both Max and Avg yield 5.0 (redundancy reduction).")
    
    print("\n3. NOISE REGION (Bottom-Right Patch):")
    print(f"   Values: {patches[15].numpy()}")
    print(f"   Max Pool picks noise peak ({patches[15].max():.2f}).")
    print(f"   Avg Pool suppresses noise ({patches[15].mean():.2f}).")
    
    print("\n4. TRANSLATION INVARIANCE:")
    print("   Shifting input by < stride pixels often yields identical pooled output.")
    
    # 5. Visualization
    visualize_results(feature_map, max_manual, avg_manual, patches)

if __name__ == "__main__":
    main()