"""
train.py
--------
The actual training loop. This is where the model learns.

THE CORE LOOP, CONCEPTUALLY:
For each batch of (input_sequence, true_next_note) pairs:
  1. Feed the input sequence into the model -> get predicted scores (logits)
     for every possible next note.
  2. Compare the prediction against the TRUE next note using a loss
     function (CrossEntropyLoss) -> a single number representing "how
     wrong was this prediction."
  3. Backpropagation: compute how much each of the model's ~1 million
     parameters contributed to that wrongness.
  4. Optimizer step: nudge every parameter slightly in the direction that
     would have reduced the error.
Repeat this for every batch, for several full passes over the data
(epochs). Over time, the model's predictions get statistically closer to
real musical patterns.

WHY CROSSENTROPYLOSS?
This is the standard loss function for "classification with more than 2
classes" — exactly our situation (predict which ONE of 507 possible notes
comes next). It compares the model's predicted score distribution against
the single correct answer and penalizes confident wrong answers more
heavily than uncertain wrong answers.

WHY ADAM OPTIMIZER?
Adam adapts its learning rate per-parameter automatically, which makes it
more forgiving of imperfect hyperparameter choices than plain SGD — a
sensible default for a project like this where we're not going to spend
days hand-tuning a learning rate schedule.
"""

import os
import time
import pickle
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from model import MusicLSTM

DATA_DIR = "../data/processed"
CHECKPOINT_DIR = "../data/checkpoints"

# --- Hyperparameters ---
BATCH_SIZE = 64
NUM_EPOCHS = 40
LEARNING_RATE = 0.001
CHECKPOINT_EVERY_N_EPOCHS = 5  # save progress periodically, not just at the very end


class NoteSequenceDataset(Dataset):
    """
    Wraps our preprocessed numpy arrays in PyTorch's Dataset interface.
    This is mostly boilerplate PyTorch wants so its DataLoader can handle
    shuffling and batching for us automatically, rather than us writing
    that logic by hand.
    """
    def __init__(self, input_sequences, target_tokens):
        # torch.long is required here because nn.Embedding expects integer
        # indices of this specific dtype, not float.
        self.X = torch.tensor(input_sequences, dtype=torch.long)
        self.y = torch.tensor(target_tokens, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def find_latest_checkpoint():
    """
    Looks in CHECKPOINT_DIR for the highest-epoch checkpoint file, if any.
    Returns the filepath and epoch number, or (None, 0) if no checkpoints exist yet.
    """
    if not os.path.exists(CHECKPOINT_DIR):
        return None, 0

    checkpoint_files = [f for f in os.listdir(CHECKPOINT_DIR) if f.startswith("model_epoch_") and f.endswith(".pt")]
    if not checkpoint_files:
        return None, 0

    # Extract the epoch number from filenames like "model_epoch_15.pt" -> 15
    epochs_found = [int(f.replace("model_epoch_", "").replace(".pt", "")) for f in checkpoint_files]
    latest_epoch = max(epochs_found)
    latest_path = os.path.join(CHECKPOINT_DIR, f"model_epoch_{latest_epoch}.pt")
    return latest_path, latest_epoch


def train():
    # --- Load preprocessed data ---
    print("Loading preprocessed data...")
    input_sequences = np.load(os.path.join(DATA_DIR, "input_sequences.npy"))
    target_tokens = np.load(os.path.join(DATA_DIR, "target_tokens.npy"))

    with open(os.path.join(DATA_DIR, "vocab.pkl"), "rb") as f:
        vocab = pickle.load(f)
    vocab_size = vocab["vocab_size"]

    print(f"Loaded {len(input_sequences):,} training sequences. Vocab size: {vocab_size}")

    dataset = NoteSequenceDataset(input_sequences, target_tokens)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # --- Set up model, loss, optimizer ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    model = MusicLSTM(vocab_size=vocab_size).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # --- RESUME LOGIC ---
    # If a checkpoint already exists, load its weights back into the model
    # and continue counting epochs from where it left off, instead of
    # starting over from a freshly-initialized (untrained) model.
    start_epoch = 1
    checkpoint_path, found_epoch = find_latest_checkpoint()
    if checkpoint_path:
        print(f"Found existing checkpoint at epoch {found_epoch}: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        print(f"Resuming training from epoch {start_epoch}.\n")
    else:
        print("No existing checkpoint found — starting fresh.\n")

    if start_epoch > NUM_EPOCHS:
        print(f"Checkpoint is already at epoch {start_epoch - 1}, which meets or exceeds "
              f"NUM_EPOCHS={NUM_EPOCHS}. Nothing to do — increase NUM_EPOCHS if you want more training.")
        return

    # --- Training loop ---
    print(f"Training epochs {start_epoch} through {NUM_EPOCHS}, batch size {BATCH_SIZE}")
    print(f"Batches per epoch: {len(dataloader)}\n")

    for epoch in range(start_epoch, NUM_EPOCHS + 1):
        model.train()  # enables dropout — different behavior than evaluation mode
        epoch_start = time.time()
        total_loss = 0.0

        for batch_idx, (inputs, targets) in enumerate(dataloader):
            inputs, targets = inputs.to(device), targets.to(device)

            # Standard PyTorch training step, four lines, always in this order:
            optimizer.zero_grad()           # clear gradients from the previous batch
            logits = model(inputs)          # forward pass: get predictions
            loss = criterion(logits, targets)  # compare predictions to truth
            loss.backward()                 # backpropagation: compute gradients
            optimizer.step()                # apply the gradient update to parameters

            total_loss += loss.item()

            # Print occasional progress WITHIN an epoch, so a long epoch
            # doesn't look frozen/hung on a slow machine.
            if (batch_idx + 1) % 200 == 0:
                print(f"  Epoch {epoch}, batch {batch_idx + 1}/{len(dataloader)}, "
                      f"running avg loss: {total_loss / (batch_idx + 1):.4f}")

        avg_loss = total_loss / len(dataloader)
        epoch_time = time.time() - epoch_start
        print(f"Epoch {epoch}/{NUM_EPOCHS} complete — avg loss: {avg_loss:.4f} — "
              f"took {epoch_time:.1f}s\n")

        # Save a checkpoint periodically AND on the final epoch, so a
        # crash or early stop doesn't waste all the progress made so far.
        if epoch % CHECKPOINT_EVERY_N_EPOCHS == 0 or epoch == NUM_EPOCHS:
            checkpoint_path = os.path.join(CHECKPOINT_DIR, f"model_epoch_{epoch}.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "vocab_size": vocab_size,
                "loss": avg_loss
            }, checkpoint_path)
            print(f"  Saved checkpoint: {checkpoint_path}\n")

    print("Training complete.")


if __name__ == "__main__":
    train()
