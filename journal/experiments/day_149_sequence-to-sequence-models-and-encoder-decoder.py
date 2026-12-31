import torch
import torch.nn as nn
import torch.optim as optim
import random
import math

# ============================================================
# Configuration
# ============================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
VOCAB_SIZE = 12          # 0-9 digits + SOS(10) + EOS(11)
SOS_TOKEN = 10
EOS_TOKEN = 11
PAD_TOKEN = 0            # also used as padding (digit 0)
MAX_LEN = 10
BATCH_SIZE = 32
HIDDEN_SIZE = 64
EMBEDDING_DIM = 32
NUM_LAYERS = 1
DROPOUT = 0.1
LR = 1e-3
EPOCHS = 15
TEACHER_FORCING_RATIO = 0.5
SEED = 149

torch.manual_seed(SEED)
random.seed(SEED)

# ============================================================
# Synthetic Task: Sequence Reversal
# Input:  [3, 7, 1, 4]  ->  Target: [4, 1, 7, 3] (with SOS/EOS)
# ============================================================
def generate_sequence(length):
    # Avoid 0 (PAD), 10 (SOS), 11 (EOS) in content
    return [random.randint(1, 9) for _ in range(length)]

def make_batch(batch_size):
    src_batch, tgt_batch = [], []
    max_src_len, max_tgt_len = 0, 0
    for _ in range(batch_size):
        length = random.randint(2, MAX_LEN)
        src = generate_sequence(length)
        tgt = src[::-1]  # reversed
        src_batch.append(src)
        tgt_batch.append(tgt)
        max_src_len = max(max_src_len, len(src))
        max_tgt_len = max(max_tgt_len, len(tgt) + 2)  # +SOS +EOS

    # Pad source (right-pad)
    src_padded = [s + [PAD_TOKEN] * (max_src_len - len(s)) for s in src_batch]
    # Target: prepend SOS, append EOS, then pad
    tgt_padded = []
    for t in tgt_batch:
        seq = [SOS_TOKEN] + t + [EOS_TOKEN]
        seq += [PAD_TOKEN] * (max_tgt_len - len(seq))
        tgt_padded.append(seq)

    src_tensor = torch.tensor(src_padded, dtype=torch.long, device=DEVICE).transpose(0, 1)  # [src_len, batch]
    tgt_tensor = torch.tensor(tgt_padded, dtype=torch.long, device=DEVICE).transpose(0, 1)  # [tgt_len, batch]
    return src_tensor, tgt_tensor

# ============================================================
# Encoder
# ============================================================
class Encoder(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_size, num_layers, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD_TOKEN)
        self.rnn = nn.LSTM(embedding_dim, hidden_size, num_layers,
                           dropout=dropout if num_layers > 1 else 0,
                           bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.hidden_size = hidden_size
        self.num_layers = num_layers

    def forward(self, src):
        # src: [src_len, batch]
        embedded = self.dropout(self.embedding(src))          # [src_len, batch, emb_dim]
        outputs, (hidden, cell) = self.rnn(embedded)          # outputs: [src_len, batch, 2*hidden]
        # Combine bidirectional hidden/cell for decoder init
        # hidden: [2*num_layers, batch, hidden] -> [num_layers, batch, 2*hidden]
        hidden = hidden.view(self.num_layers, 2, -1, self.hidden_size)
        hidden = torch.cat([hidden[:, 0], hidden[:, 1]], dim=2)  # [num_layers, batch, 2*hidden]
        cell = cell.view(self.num_layers, 2, -1, self.hidden_size)
        cell = torch.cat([cell[:, 0], cell[:, 1]], dim=2)
        return outputs, hidden, cell

# ============================================================
# Attention
# ============================================================
class Attention(nn.Module):
    def __init__(self, enc_hidden_dim, dec_hidden_dim):
        super().__init__()
        self.attn = nn.Linear(enc_hidden_dim + dec_hidden_dim, dec_hidden_dim)
        self.v = nn.Linear(dec_hidden_dim, 1, bias=False)

    def forward(self, hidden, encoder_outputs):
        # hidden: [batch, dec_hidden_dim]
        # encoder_outputs: [src_len, batch, enc_hidden_dim]
        src_len = encoder_outputs.shape[0]
        batch = encoder_outputs.shape[1]
        hidden = hidden.unsqueeze(0).repeat(src_len, 1, 1)    # [src_len, batch, dec_hidden]
        encoder_outputs = encoder_outputs.permute(1, 0, 2)    # [batch, src_len, enc_hidden]
        hidden = hidden.permute(1, 0, 2)                      # [batch, src_len, dec_hidden]
        energy = torch.tanh(self.attn(torch.cat([hidden, encoder_outputs], dim=2)))  # [batch, src_len, dec_hidden]
        attention = self.v(energy).squeeze(2)                 # [batch, src_len]
        return torch.softmax(attention, dim=1)                # [batch, src_len]

# ============================================================
# Decoder with Attention
# ============================================================
class Decoder(nn.Module):
    def __init__(self, vocab_size, embedding_dim, enc_hidden_dim, dec_hidden_dim, num_layers, dropout, attention):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD_TOKEN)
        self.rnn = nn.LSTM(embedding_dim + enc_hidden_dim, dec_hidden_dim, num_layers,
                           dropout=dropout if num_layers > 1 else 0)
        self.fc_out = nn.Linear(dec_hidden_dim + enc_hidden_dim + embedding_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)
        self.attention = attention
        self.dec_hidden_dim = dec_hidden_dim
        self.enc_hidden_dim = enc_hidden_dim

    def forward(self, input_token, hidden, cell, encoder_outputs):
        # input_token: [batch]
        # hidden: [num_layers, batch, dec_hidden]
        # cell:   [num_layers, batch, dec_hidden]
        # encoder_outputs: [src_len, batch, enc_hidden]
        input_token = input_token.unsqueeze(0)                  # [1, batch]
        embedded = self.dropout(self.embedding(input_token))    # [1, batch, emb_dim]

        # Attention uses last layer hidden
        attn_weights = self.attention(hidden[-1], encoder_outputs)  # [batch, src_len]
        attn_weights = attn_weights.unsqueeze(1)                # [batch, 1, src_len]
        encoder_outputs_t = encoder_outputs.permute(1, 0, 2)    # [batch, src_len, enc_hidden]
        context = torch.bmm(attn_weights, encoder_outputs_t)    # [batch, 1, enc_hidden]
        context = context.permute(1, 0, 2)                      # [1, batch, enc_hidden]

        rnn_input = torch.cat([embedded, context], dim=2)       # [1, batch, emb+enc_hidden]
        output, (hidden, cell) = self.rnn(rnn_input, (hidden, cell))  # output: [1, batch, dec_hidden]

        # Prediction
        embedded = embedded.squeeze(0)                          # [batch, emb_dim]
        output = output.squeeze(0)                              # [batch, dec_hidden]
        context = context.squeeze(0)                            # [batch, enc_hidden]
        pred = self.fc_out(torch.cat([output, context, embedded], dim=1))  # [batch, vocab]
        return pred, hidden, cell, attn_weights.squeeze(1)

# ============================================================
# Seq2Seq Wrapper
# ============================================================
class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src, tgt, teacher_forcing_ratio=0.5):
        # src: [src_len, batch], tgt: [tgt_len, batch]
        batch = src.shape[1]
        tgt_len = tgt.shape[0]
        vocab_size = self.decoder.vocab_size
        outputs = torch.zeros(tgt_len, batch, vocab_size, device=self.device)

        encoder_outputs, hidden, cell = self.encoder(src)
        # Decoder hidden size is 2*hidden (from bidirectional encoder)
        # But decoder expects dec_hidden_dim = 2*hidden (we set it so)
        input_token = tgt[0]  # SOS

        for t in range(1, tgt_len):
            pred, hidden, cell, _ = self.decoder(input_token, hidden, cell, encoder_outputs)
            outputs[t] = pred
            teacher_force = random.random() < teacher_forcing_ratio
            top1 = pred.argmax(1)
            input_token = tgt[t] if teacher_force else top1

        return outputs

    def translate(self, src, max_len=20):
        # src: [src_len, 1] (batch=1)
        self.eval()
        with torch.no_grad():
            encoder_outputs, hidden, cell = self.encoder(src)
            input_token = torch.tensor([SOS_TOKEN], device=self.device)
            outputs = []
            attentions = []
            for _ in range(max_len):
                pred, hidden, cell, attn = self.decoder(input_token, hidden, cell, encoder_outputs)
                top1 = pred.argmax(1).item()
                outputs.append(top1)
                attentions.append(attn.cpu().numpy())
                if top1 == EOS_TOKEN:
                    break
                input_token = torch.tensor([top1], device=self.device)
        return outputs, attentions

# ============================================================
# Training / Evaluation
# ============================================================
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_epoch(model, optimizer, criterion, clip=1.0):
    model.train()
    epoch_loss = 0
    num_batches = 100  # batches per epoch
    for _ in range(num_batches):
        src, tgt = make_batch(BATCH_SIZE)
        optimizer.zero_grad()
        output = model(src, tgt, TEACHER_FORCING_RATIO)
        # output: [tgt_len, batch, vocab], tgt: [tgt_len, batch]
        # Ignore first token (SOS) in loss
        output_dim = output.shape[-1]
        output = output[1:].view(-1, output_dim)
        tgt = tgt[1:].view(-1)
        loss = criterion(output, tgt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        epoch_loss += loss.item()
    return epoch_loss / num_batches

def evaluate(model, criterion):
    model.eval()
    epoch_loss = 0
    num_batches = 20
    with torch.no_grad():
        for _ in range(num_batches):
            src, tgt = make_batch(BATCH_SIZE)
            output = model(src, tgt, 0.0)  # no teacher forcing
            output_dim = output.shape[-1]
            output = output[1:].view(-1, output_dim)
            tgt = tgt[1:].view(-1)
            loss = criterion(output, tgt)
            epoch_loss += loss.item()
    return epoch_loss / num_batches

def decode_sequence(seq):
    # Remove SOS/EOS/PAD
    tokens = []
    for tok in seq:
        if tok == EOS_TOKEN or tok == PAD_TOKEN:
            break
        if tok != SOS_TOKEN:
            tokens.append(str(tok))
    return " ".join(tokens) if tokens else "(empty)"

# ============================================================
# Main
# ============================================================
def main():
    print(f"Device: {DEVICE}")
    print(f"Seed: {SEED}")
    print("=" * 60)

    # Model
    attention = Attention(enc_hidden_dim=2*HIDDEN_SIZE, dec_hidden_dim=2*HIDDEN_SIZE)
    encoder = Encoder(VOCAB_SIZE, EMBEDDING_DIM, HIDDEN_SIZE, NUM_LAYERS, DROPOUT).to(DEVICE)
    decoder = Decoder(VOCAB_SIZE, EMBEDDING_DIM, 2*HIDDEN_SIZE, 2*HIDDEN_SIZE,
                      NUM_LAYERS, DROPOUT, attention).to(DEVICE)
    model = Seq2Seq(encoder, decoder, DEVICE).to(DEVICE)

    print(f"Encoder parameters: {count_parameters(encoder):,}")
    print(f"Decoder parameters: {count_parameters(decoder):,}")
    print(f"Total parameters: {count_parameters(model):,}")
    print("=" * 60)

    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_TOKEN)

    # Training loop
    best_val_loss = float('inf')
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_epoch(model, optimizer, criterion)
        val_loss = evaluate(model, criterion)
        print(f"Epoch {epoch:2d}/{EPOCHS} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "best_seq2seq.pt")

    print("=" * 60)
    print("Training complete. Loading best model for inference demo...")
    model.load_state_dict(torch.load("best_seq2seq.pt", map_location=DEVICE))

    # Inference demo
    print("\n--- Inference Examples ---")
    for _ in range(5):
        length = random.randint(3, 8)
        src_seq = generate_sequence(length)
        src_tensor = torch.tensor([src_seq], device=DEVICE).transpose(0, 1)  # [len, 1]
        pred_tokens, attns = model.translate(src_tensor)
        tgt_seq = src_seq[::-1]
        print(f"Input:    {src_seq}")
        print(f"Target:   {tgt_seq}")
        print(f"Predicted:{pred_tokens}")
        print(f"Match:    {pred_tokens == tgt_seq}")
        print("-" * 40)

    # Quick attention visualization (text-based)
    print("\n--- Attention Heatmap (last example) ---")
    src_len = len(src_seq)
    tgt_len = len(pred_tokens)
    print(f"Source indices: {list(range(src_len))}")
    print(f"Source tokens:  {src_seq}")
    print(f"Target tokens:  {pred_tokens}")
    print("Attention weights (rows=target steps, cols=source positions):")
    for i, attn in enumerate(attns[:tgt_len]):
        row = " ".join(f"{w:.2f}" for w in attn[:src_len])
        print(f"  Step {i:2d} ({pred_tokens[i] if i < len(pred_tokens) else '?'}) : {row}")

if __name__ == "__main__":
    main()