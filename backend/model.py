"""
model.py
--------
The LSTM architecture that learns to predict "what note comes next."

WHY AN LSTM (AND NOT A SIMPLE RNN)?
A plain RNN struggles to remember information from many steps ago — its
memory tends to fade out over a long sequence (the "vanishing gradient"
problem). An LSTM (Long Short-Term Memory) has an internal gating
mechanism specifically designed to preserve relevant information over
longer sequences, which matters here since musical phrases often depend
on notes played 10-40 steps earlier (e.g. returning to a melody's opening
note, or completing a repeated pattern).

THE FORWARD PASS, STEP BY STEP:
  1. Input: a batch of integer sequences, shape (batch_size, seq_len)
     e.g. (64, 50) — 64 songs' worth of windows, 50 notes each.
  2. Embedding: each integer becomes a vector. Shape becomes
     (batch_size, seq_len, embedding_dim) — e.g. (64, 50, 100).
  3. LSTM: processes the sequence step by step, updating its internal
     memory at each position. We only care about its output at the FINAL
     time step — that's its summary of "everything relevant about this
     50-note window," which is what we use to predict note 51.
  4. Dropout: randomly zero out some of that summary during training only
     (never during generation/evaluation) to reduce overfitting.
  5. Linear layer: projects the LSTM's summary (size hidden_dim) into
     vocab_size raw scores, one per possible next note. These are called
     "logits" — not yet probabilities, just relative scores.
"""

import torch
import torch.nn as nn


class MusicLSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim=100, hidden_dim=256, num_layers=2, dropout=0.3):
        super().__init__()

        # Turns integer note IDs into dense vectors the network can do
        # math on. The network LEARNS these vectors during training —
        # notes that tend to appear in similar contexts will end up with
        # similar embedding vectors, similar to how word embeddings work
        # in NLP.
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

        # num_layers=2 stacks two LSTM layers — the first learns lower-level
        # patterns, the second builds on top of that. batch_first=True just
        # means our tensors are shaped (batch, sequence, features) rather
        # than (sequence, batch, features), which is the more intuitive
        # ordering and matches how we built our data in preprocess.py.
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0  # dropout between LSTM layers only makes sense with 2+ layers
        )

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        # x shape: (batch_size, seq_len) — integer note IDs

        embedded = self.embedding(x)
        # embedded shape: (batch_size, seq_len, embedding_dim)

        lstm_out, _ = self.lstm(embedded)
        # lstm_out shape: (batch_size, seq_len, hidden_dim)
        # The underscore discards the final hidden/cell state — we don't
        # need it here since we're not doing anything stateful across batches.

        # We only want the LAST time step's output — that's the summary
        # of the entire input window, which is what predicts the NEXT note.
        last_step_out = lstm_out[:, -1, :]
        # shape: (batch_size, hidden_dim)

        dropped = self.dropout(last_step_out)
        logits = self.fc(dropped)
        # shape: (batch_size, vocab_size) — one score per possible next note

        return logits


# Quick sanity test — confirms the model can actually process a batch of
# the right shape and produce output of the right shape, BEFORE we wire
# it into the full training loop. Run `python model.py` directly to check.
if __name__ == "__main__":
    vocab_size = 507  # matches our real dataset's vocabulary size
    batch_size = 8
    seq_len = 50

    model = MusicLSTM(vocab_size=vocab_size)

    # Fake a batch of input data: random integers in [0, vocab_size)
    fake_input = torch.randint(0, vocab_size, (batch_size, seq_len))

    output = model(fake_input)

    print(f"Input shape:  {fake_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Expected output shape: ({batch_size}, {vocab_size})")
    assert output.shape == (batch_size, vocab_size), "Shape mismatch!"
    print("\nModel architecture check passed.")

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total trainable parameters: {total_params:,}")
