import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class SelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads=1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"
        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x, mask=None):
        batch_size, seq_len, _ = x.shape
        qkv = self.qkv_proj(x).reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, batch, heads, seq, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).reshape(batch_size, seq_len, self.embed_dim)
        return self.out_proj(attn_output), attn_weights

class CrossAttention(nn.Module):
    def __init__(self, embed_dim, num_heads=1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.kv_proj = nn.Linear(embed_dim, 2 * embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, query, key_value, mask=None):
        batch_size, q_len, _ = query.shape
        _, kv_len, _ = key_value.shape
        q = self.q_proj(query).reshape(batch_size, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(key_value).reshape(batch_size, kv_len, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).reshape(batch_size, q_len, self.embed_dim)
        return self.out_proj(attn_output), attn_weights

def main():
    torch.manual_seed(42)
    batch_size = 2
    seq_len = 5
    embed_dim = 16
    num_heads = 2

    # Self-attention demo
    print("=== Self-Attention ===")
    x = torch.randn(batch_size, seq_len, embed_dim)
    self_attn = SelfAttention(embed_dim, num_heads)
    out_self, weights_self = self_attn(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out_self.shape}")
    print(f"Attention weights shape: {weights_self.shape}")  # (batch, heads, seq, seq)
    print(f"Sample attention weights (batch 0, head 0):\n{weights_self[0, 0].detach().numpy()}")

    # Cross-attention demo
    print("\n=== Cross-Attention ===")
    query = torch.randn(batch_size, 3, embed_dim)  # e.g., decoder sequence length 3
    key_value = torch.randn(batch_size, seq_len, embed_dim)  # encoder sequence length 5
    cross_attn = CrossAttention(embed_dim, num_heads)
    out_cross, weights_cross = cross_attn(query, key_value)
    print(f"Query shape: {query.shape}")
    print(f"Key/Value shape: {key_value.shape}")
    print(f"Output shape: {out_cross.shape}")
    print(f"Attention weights shape: {weights_cross.shape}")  # (batch, heads, q_len, kv_len)
    print(f"Sample attention weights (batch 0, head 0):\n{weights_cross[0, 0].detach().numpy()}")

    # Demonstrate masking (causal for self-attention)
    print("\n=== Causal Masking in Self-Attention ===")
    causal_mask = torch.tril(torch.ones(seq_len, seq_len)).bool().unsqueeze(0).unsqueeze(0)  # (1,1,seq,seq)
    out_masked, weights_masked = self_attn(x, mask=causal_mask)
    print(f"Masked attention weights (batch 0, head 0):\n{weights_masked[0, 0].detach().numpy()}")

if __name__ == "__main__":
    main()