import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np

torch.manual_seed(42)
np.random.seed(42)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
D_MODEL = 64
NHEAD = 4
NUM_ENCODER_LAYERS = 2
NUM_DECODER_LAYERS = 2
DIM_FEEDFORWARD = 128
DROPOUT = 0.1
VOCAB_SIZE = 20
MAX_LEN = 20
BATCH_SIZE = 32
EPOCHS = 10
LR = 0.001

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.1):
        super().__init__()
        assert d_model % nhead == 0
        self.d_model = d_model
        self.nhead = nhead
        self.d_k = d_model // nhead
        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.out_linear = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None):
        batch_size = query.size(1)
        q = self.q_linear(query).view(-1, batch_size, self.nhead, self.d_k).transpose(1, 2)
        k = self.k_linear(key).view(-1, batch_size, self.nhead, self.d_k).transpose(1, 2)
        v = self.v_linear(value).view(-1, batch_size, self.nhead, self.d_k).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        context = torch.matmul(attn, v)
        context = context.transpose(1, 2).contiguous().view(-1, batch_size, self.d_model)
        output = self.out_linear(context)
        return output, attn

class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, nhead, dropout)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src, src_mask=None):
        attn_out, attn_weights = self.self_attn(src, src, src, src_mask)
        src = src + self.dropout(attn_out)
        src = self.norm1(src)
        ff_out = self.feed_forward(src)
        src = src + self.dropout(ff_out)
        src = self.norm2(src)
        return src, attn_weights

class TransformerDecoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, nhead, dropout)
        self.cross_attn = MultiHeadAttention(d_model, nhead, dropout)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None):
        self_attn_out, self_attn_weights = self.self_attn(tgt, tgt, tgt, tgt_mask)
        tgt = tgt + self.dropout(self_attn_out)
        tgt = self.norm1(tgt)
        cross_attn_out, cross_attn_weights = self.cross_attn(tgt, memory, memory, memory_mask)
        tgt = tgt + self.dropout(cross_attn_out)
        tgt = self.norm2(tgt)
        ff_out = self.feed_forward(tgt)
        tgt = tgt + self.dropout(ff_out)
        tgt = self.norm3(tgt)
        return tgt, self_attn_weights, cross_attn_weights

class Transformer(nn.Module):
    def __init__(self, vocab_size, d_model, nhead, num_encoder_layers, num_decoder_layers,
                 dim_feedforward, dropout, max_len):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, dropout, max_len)
        self.encoder_layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_encoder_layers)
        ])
        self.decoder_layers = nn.ModuleList([
            TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_decoder_layers)
        ])
        self.fc_out = nn.Linear(d_model, vocab_size)
        self.d_model = d_model

    def forward(self, src, tgt, src_mask=None, tgt_mask=None, memory_mask=None):
        src_emb = self.embedding(src) * math.sqrt(self.d_model)
        src_emb = self.pos_encoder(src_emb)
        tgt_emb = self.embedding(tgt) * math.sqrt(self.d_model)
        tgt_emb = self.pos_encoder(tgt_emb)

        enc_output = src_emb
        enc_attns = []
        for layer in self.encoder_layers:
            enc_output, attn = layer(enc_output, src_mask)
            enc_attns.append(attn)

        dec_output = tgt_emb
        dec_self_attns = []
        dec_cross_attns = []
        for layer in self.decoder_layers:
            dec_output, self_attn, cross_attn = layer(dec_output, enc_output, tgt_mask, memory_mask)
            dec_self_attns.append(self_attn)
            dec_cross_attns.append(cross_attn)

        output = self.fc_out(dec_output)
        return output, enc_attns, dec_self_attns, dec_cross_attns

def generate_square_subsequent_mask(sz):
    mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
    mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
    return mask

def generate_batch(batch_size, max_len, vocab_size):
    seq_len = np.random.randint(3, max_len + 1)
    data = np.random.randint(3, vocab_size, size=(seq_len, batch_size))
    src = np.vstack([np.full((1, batch_size), 1), data, np.full((1, batch_size), 2)])
    tgt = src.copy()
    dec_in = tgt[:-1]
    dec_target = tgt[1:]
    return torch.tensor(src, dtype=torch.long), torch.tensor(dec_in, dtype=torch.long), torch.tensor(dec_target, dtype=torch.long)

def train():
    model = Transformer(VOCAB_SIZE, D_MODEL, NHEAD, NUM_ENCODER_LAYERS, NUM_DECODER_LAYERS,
                        DIM_FEEDFORWARD, DROPOUT, MAX_LEN).to(DEVICE)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    print(f"Training on {DEVICE}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        num_batches = 100
        for _ in range(num_batches):
            src, dec_in, dec_target = generate_batch(BATCH_SIZE, MAX_LEN, VOCAB_SIZE)
            src, dec_in, dec_target = src.to(DEVICE), dec_in.to(DEVICE), dec_target.to(DEVICE)

            tgt_seq_len = dec_in.size(0)
            tgt_mask = generate_square_subsequent_mask(tgt_seq_len).to(DEVICE)

            optimizer.zero_grad()
            output, _, _, _ = model(src, dec_in, None, tgt_mask, None)
            loss = criterion(output.view(-1, VOCAB_SIZE), dec_target.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / num_batches
        print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {avg_loss:.4f}")

    model.eval()
    with torch.no_grad():
        src, dec_in, dec_target = generate_batch(1, MAX_LEN, VOCAB_SIZE)
        src, dec_in, dec_target = src.to(DEVICE), dec_in.to(DEVICE), dec_target.to(DEVICE)
        tgt_seq_len = dec_in.size(0)
        tgt_mask = generate_square_subsequent_mask(tgt_seq_len).to(DEVICE)
        output, enc_attns, dec_self_attns, dec_cross_attns = model(src, dec_in, None, tgt_mask, None)
        pred = output.argmax(dim=-1).cpu().numpy().flatten()
        target = dec_target.cpu().numpy().flatten()
        src_tokens = src.cpu().numpy().flatten()

        print("\n--- Sample Evaluation ---")
        print(f"Source (with SOS/EOS): {src_tokens}")
        print(f"Target (shifted):      {target}")
        print(f"Predicted:             {pred}")
        print(f"Match: {np.array_equal(pred, target)}")

        print("\n--- Attention Weights (Last Decoder Layer, Head 0) ---")
        cross_attn = dec_cross_attns[-1][0, 0].cpu().numpy()
        print("Cross-Attention (Decoder->Encoder) shape:", cross_attn.shape)
        print("Cross-Attention (first 5 rows):")
        print(cross_attn[:5, :5])

        self_attn = dec_self_attns[-1][0, 0].cpu().numpy()
        print("\nDecoder Self-Attention shape:", self_attn.shape)
        print("Decoder Self-Attention (first 5 rows):")
        print(self_attn[:5, :5])

if __name__ == "__main__":
    train()