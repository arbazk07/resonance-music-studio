"""
preprocess.py
--------------
Converts our 204 MIDI files into something a neural network can actually
train on: fixed-length integer sequences.

THE BIG PICTURE:
A neural network can't read "C4" or chord "0.4.7" — it only understands
numbers. So we do this in stages:

  1. Parse every MIDI file into a flat list of note/chord tokens
     (same extraction logic as inspect_dataset.py).
  2. Build a vocabulary: every unique token gets assigned an integer ID.
     e.g. {"C4": 0, "D4": 1, "0.4.7": 2, ...}
  3. Convert every song's token sequence into a sequence of integer IDs.
  4. Slice each song into overlapping windows using a "sliding window":
     given SEQUENCE_LENGTH consecutive notes, the label is the NEXT note.
     This (input_window, next_note) pair is one training example.

WHY SLIDING WINDOWS?
This is what teaches the LSTM "given recent musical context, what's a
plausible next note?" — which is exactly the skill we want it to learn,
and exactly how it will be used later during generation (predict one note,
append it, slide the window forward, repeat).
"""

import os
import pickle
import numpy as np
from music21 import converter, note, chord

MIDI_DIR = "../data/midi"
OUTPUT_DIR = "../data/processed"

# How many previous notes the model looks at to predict the next one.
# 50 is a reasonable starting point: long enough to capture short melodic
# phrases, short enough to keep training sequences fast on CPU.
SEQUENCE_LENGTH = 50


def extract_tokens_from_file(filepath):
    """
    Parses one MIDI file into a flat list of note/chord string tokens.
    Same logic as inspect_dataset.py — kept consistent on purpose, since
    using a different extraction method here would create a mismatch
    between what we measured and what we actually train on.
    """
    tokens = []
    midi_stream = converter.parse(filepath)

    for element in midi_stream.flatten().notes:
        if isinstance(element, note.Note):
            tokens.append(str(element.pitch))
        elif isinstance(element, chord.Chord):
            tokens.append(".".join(str(n) for n in element.normalOrder))

    return tokens


def build_dataset():
    midi_files = [f for f in os.listdir(MIDI_DIR) if f.endswith((".mid", ".midi"))]
    print(f"Processing {len(midi_files)} MIDI files...")

    # Step 1: extract tokens from every song, keeping songs SEPARATE.
    # This matters — we must not slide a training window across the
    # boundary between two unrelated songs, or the model would learn
    # nonsense transitions that never actually occurred in real music.
    all_songs_tokens = []
    for i, filename in enumerate(midi_files):
        filepath = os.path.join(MIDI_DIR, filename)
        try:
            tokens = extract_tokens_from_file(filepath)
            if len(tokens) > SEQUENCE_LENGTH:  # skip songs too short to form even one window
                all_songs_tokens.append(tokens)
        except Exception as e:
            print(f"  Skipping '{filename}': {e}")

        if (i + 1) % 50 == 0:
            print(f"  Parsed {i + 1}/{len(midi_files)} files...")

    print(f"Usable songs (long enough for at least one sequence): {len(all_songs_tokens)}")

    # Step 2: build the vocabulary from EVERY token across EVERY song.
    all_tokens_flat = [tok for song in all_songs_tokens for tok in song]
    vocabulary = sorted(set(all_tokens_flat))
    token_to_id = {token: idx for idx, token in enumerate(vocabulary)}
    id_to_token = {idx: token for idx, token in enumerate(vocabulary)}

    vocab_size = len(vocabulary)
    print(f"Vocabulary size: {vocab_size}")

    # Step 3 + 4: convert each song to integer IDs, then slide a window
    # across it to build (input_sequence, next_token) training pairs.
    input_sequences = []
    target_tokens = []

    for song_tokens in all_songs_tokens:
        song_ids = [token_to_id[tok] for tok in song_tokens]

        # Slide a window of length SEQUENCE_LENGTH across this song.
        # At each position, the window is the input, and the very next
        # token after the window is the label we want the model to predict.
        for i in range(len(song_ids) - SEQUENCE_LENGTH):
            input_sequences.append(song_ids[i : i + SEQUENCE_LENGTH])
            target_tokens.append(song_ids[i + SEQUENCE_LENGTH])

    print(f"Total training sequences generated: {len(input_sequences)}")

    # Save everything we'll need later: the actual training arrays, AND
    # the vocabulary mappings (without these, we couldn't turn the
    # model's numeric predictions back into real notes during generation).
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    np.save(os.path.join(OUTPUT_DIR, "input_sequences.npy"), np.array(input_sequences))
    np.save(os.path.join(OUTPUT_DIR, "target_tokens.npy"), np.array(target_tokens))

    with open(os.path.join(OUTPUT_DIR, "vocab.pkl"), "wb") as f:
        pickle.dump({
            "token_to_id": token_to_id,
            "id_to_token": id_to_token,
            "vocab_size": vocab_size,
            "sequence_length": SEQUENCE_LENGTH
        }, f)

    print(f"\nSaved to {OUTPUT_DIR}/:")
    print(f"  input_sequences.npy  shape: ({len(input_sequences)}, {SEQUENCE_LENGTH})")
    print(f"  target_tokens.npy    shape: ({len(target_tokens)},)")
    print(f"  vocab.pkl            (token<->id mappings + vocab_size + sequence_length)")


if __name__ == "__main__":
    build_dataset()
