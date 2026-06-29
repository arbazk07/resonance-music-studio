"""
generate.py
-----------
Uses our trained LSTM to generate a brand new sequence of notes, then
converts that sequence back into a real, playable MIDI file.

THE GENERATION LOOP:
  1. Start with a SEED — a short real sequence of notes (borrowed from one
     of our training songs), to give the model valid musical context to
     continue from. Starting from random noise would give the model
     nothing sensible to build on for its first few predictions.
  2. Feed the current window into the model -> get a probability
     distribution over all 507 possible next notes.
  3. SAMPLE one note from that distribution (see TEMPERATURE explanation
     below) rather than always taking the single most likely note.
  4. Append the sampled note to our growing sequence.
  5. Slide the window forward by one (drop the oldest note from the
     window, the just-generated note becomes part of the new window).
  6. Repeat steps 2-5 for as many notes as we want to generate.

WHY SAMPLE INSTEAD OF ALWAYS PICKING THE TOP PREDICTION (GREEDY DECODING)?
Greedy decoding (always picking the #1 predicted note) tends to get stuck
in short repetitive loops — e.g. bouncing between the same 2-3 notes
forever — because once the model is confident about a pattern, picking
the top choice every time reinforces that same pattern endlessly.
Sampling introduces controlled randomness that breaks these loops while
still respecting the model's learned probabilities.

WHAT IS TEMPERATURE?
Before sampling, we divide the model's raw output scores (logits) by a
"temperature" value, then apply softmax to turn them into probabilities.
  - LOW temperature (e.g. 0.5): sharpens the distribution -> the model's
    top choices become even MORE likely to be picked -> conservative,
    safe, but can still loop.
  - HIGH temperature (e.g. 1.3): flattens the distribution -> less-likely
    notes get picked more often -> more variety, but can become noisy
    or unmusical if pushed too far.
  - 1.0 is "neutral" (no adjustment). We default to 0.9 as a reasonable
    balance, but this is worth experimenting with.
"""

import os
import pickle
import argparse
import torch
import torch.nn.functional as F
from music21 import stream, note, chord, duration
from model import MusicLSTM
from seeds import get_seed_tokens, list_available_motifs

DATA_DIR = "../data/processed"
CHECKPOINT_DIR = "../data/checkpoints"
OUTPUT_DIR = "../data/generated"


def load_model_and_vocab(checkpoint_path):
    with open(os.path.join(DATA_DIR, "vocab.pkl"), "rb") as f:
        vocab = pickle.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MusicLSTM(vocab_size=vocab["vocab_size"]).to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()  # IMPORTANT: disables dropout, which we only want active during training

    print(f"Loaded model from {checkpoint_path} (trained to epoch {checkpoint['epoch']}, "
          f"loss {checkpoint['loss']:.4f})")

    return model, vocab, device


def generate_continuation(model, vocab, device, starting_window, num_notes_to_generate, temperature):
    """
    The core generation loop. Takes a STARTING WINDOW (a list of token
    IDs, exactly `sequence_length` long) and generates `num_notes_to_generate`
    new tokens that continue from it.

    This function doesn't care whether the starting window came from a
    fresh seed motif or from truncating an earlier generation — both
    cases are handled identically, which is exactly what lets us support
    "regenerate everything after this point" as a feature: we just need
    to pass in the kept portion of a previous generation as the starting
    window here, instead of a brand-new motif.
    """
    id_to_token = vocab["id_to_token"]

    current_window = list(starting_window)
    generated_ids = []

    with torch.no_grad():  # we're not training, so no need to track gradients — saves memory/time
        for _ in range(num_notes_to_generate):
            input_tensor = torch.tensor([current_window], dtype=torch.long).to(device)
            logits = model(input_tensor)

            # Apply temperature: dividing logits before softmax is the
            # standard way to control how "sharp" vs "flat" the resulting
            # probability distribution is.
            scaled_logits = logits / temperature
            probabilities = F.softmax(scaled_logits, dim=-1).squeeze()

            # Sample ONE note ID according to these probabilities, rather
            # than always taking the single most likely one — greedy
            # decoding tends to get stuck looping the same few notes.
            next_id = torch.multinomial(probabilities, num_samples=1).item()

            generated_ids.append(next_id)
            current_window = current_window[1:] + [next_id]

    return [id_to_token[i] for i in generated_ids]


def generate_from_motif(model, vocab, device, motif_id, num_notes_to_generate=300, temperature=0.95):
    """
    Starts a brand-new piece from one of our hand-crafted seed motifs.
    Returns the FULL token sequence (seed + generated), since the seed
    itself is short and musically meaningful enough to be worth keeping
    as the audible opening of the piece, not just a throwaway prompt.
    """
    token_to_id = vocab["token_to_id"]
    id_to_token = vocab["id_to_token"]

    seed_ids = get_seed_tokens(motif_id, token_to_id)
    seed_tokens = [id_to_token[i] for i in seed_ids]

    continuation_tokens = generate_continuation(
        model, vocab, device,
        starting_window=seed_ids,
        num_notes_to_generate=num_notes_to_generate,
        temperature=temperature
    )

    return seed_tokens + continuation_tokens


def continue_from_tokens(model, vocab, device, existing_tokens, cutoff_index, num_notes_to_generate=200, temperature=0.95):
    """
    Implements "regenerate everything after this point": keeps
    existing_tokens[:cutoff_index] exactly as-is, and generates a brand
    new continuation starting from there — used when the user clicks a
    point on the piano-roll timeline and asks for a fresh continuation
    from that moment onward.

    The model needs exactly `sequence_length` tokens of context to make a
    prediction. If the kept portion is SHORTER than that (the user
    clicked very early in the piece), we can't run the model on it
    directly — instead we pad the window by reusing the kept tokens
    themselves, repeated, which keeps the model fed with real musical
    content rather than an arbitrary filler value.
    """
    sequence_length = vocab["sequence_length"]
    token_to_id = vocab["token_to_id"]

    kept_tokens = existing_tokens[:cutoff_index]
    if len(kept_tokens) == 0:
        raise ValueError("cutoff_index must keep at least one token.")

    kept_ids = [token_to_id[t] for t in kept_tokens]

    if len(kept_ids) >= sequence_length:
        starting_window = kept_ids[-sequence_length:]
    else:
        # Repeat the kept tokens to fill the required window length,
        # ending with the real kept content most recent in the window
        # (closest to the prediction point) — this matters more than the
        # padding at the start, since the LSTM weighs recent context most heavily.
        repeats_needed = (sequence_length // len(kept_ids)) + 1
        padded = (kept_ids * repeats_needed)[-sequence_length:]
        starting_window = padded

    continuation_tokens = generate_continuation(
        model, vocab, device,
        starting_window=starting_window,
        num_notes_to_generate=num_notes_to_generate,
        temperature=temperature
    )

    return kept_tokens + continuation_tokens


def compute_diversity_stats(tokens):
    """
    Computes simple stats describing how repetitive vs varied a generated
    sequence is. We measured exactly this informally while comparing
    temperature settings — this formalizes it so the frontend can display
    a real number instead of just "trust me, it sounds different."
    """
    total = len(tokens)
    unique_count = len(set(tokens))

    immediate_repeats = sum(1 for i in range(1, total) if tokens[i] == tokens[i - 1])
    repeat_pct = round((immediate_repeats / total) * 100, 1) if total > 0 else 0

    max_streak = 1
    current_streak = 1
    for i in range(1, total):
        if tokens[i] == tokens[i - 1]:
            current_streak += 1
            max_streak = max(max_streak, current_streak)
        else:
            current_streak = 1

    return {
        "total_notes": total,
        "unique_tokens": unique_count,
        "repeat_percentage": repeat_pct,
        "longest_streak": max_streak
    }


def tokens_to_midi(tokens, output_path, note_duration=0.5):
    """
    Converts our generated list of string tokens (e.g. "C4", "0.4.7") back
    into an actual playable MIDI file using music21.

    Recall from preprocess.py: a plain note token is just a pitch name
    ("C4"). A chord token is a dot-joined string of pitch CLASSES (0-11,
    where 0=C, 1=C#, etc.) — NOT full pitch names with octaves. This means
    we have to reconstruct actual pitches for chords, which is slightly
    more involved than for single notes.
    """
    output_stream = stream.Stream()

    for token in tokens:
        # A note name always contains a letter (C, D, E, F, G, A, B) — e.g.
        # "C4", "F#3". A chord-derived token is always purely numeric:
        # either multiple pitch classes joined by dots ("0.4.7") OR, when
        # music21 only found a single pitch class in that chord slice, a
        # bare digit with NO dot ("0"). Checking for a dot alone (the
        # original bug) incorrectly treated that single-digit case as a
        # note name and crashed trying to parse "1" as a pitch.
        is_chord_token = token.replace(".", "").isdigit()

        if is_chord_token:
            pitch_classes = [int(p) for p in token.split(".")]
            chord_notes = [note.Note(pc + 60) for pc in pitch_classes]  # MIDI 60 = middle C
            new_chord = chord.Chord(chord_notes)
            new_chord.duration = duration.Duration(note_duration)
            output_stream.append(new_chord)
        else:
            # This is a single note, e.g. "C4" — music21 can parse this directly.
            new_note = note.Note(token)
            new_note.duration = duration.Duration(note_duration)
            output_stream.append(new_note)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    output_stream.write("midi", fp=output_path)
    print(f"Saved generated MIDI to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate new music from a trained checkpoint.")
    parser.add_argument("--checkpoint", type=str, default=None,
                         help="Path to a .pt checkpoint file. Defaults to the latest one found.")
    parser.add_argument("--motif", type=str, default="rising_arpeggio",
                         help=f"Which seed motif to start from. Options: {[m['id'] for m in list_available_motifs()]}")
    parser.add_argument("--length", type=int, default=300,
                         help="Number of notes/chords to generate (in addition to the seed motif).")
    parser.add_argument("--temperature", type=float, default=0.95,
                         help="Sampling temperature: lower = safer/more repetitive, higher = more random.")
    parser.add_argument("--output", type=str, default="../data/generated/output.mid",
                         help="Where to save the generated MIDI file.")
    args = parser.parse_args()

    checkpoint_path = args.checkpoint
    if checkpoint_path is None:
        checkpoint_files = [f for f in os.listdir(CHECKPOINT_DIR) if f.startswith("model_epoch_")]
        if not checkpoint_files:
            print(f"No checkpoints found in {CHECKPOINT_DIR}/. Train the model first with train.py.")
            return
        latest = max(checkpoint_files, key=lambda f: int(f.replace("model_epoch_", "").replace(".pt", "")))
        checkpoint_path = os.path.join(CHECKPOINT_DIR, latest)

    model, vocab, device = load_model_and_vocab(checkpoint_path)

    print(f"Generating {args.length} notes from motif '{args.motif}' at temperature {args.temperature}...")
    generated_tokens = generate_from_motif(
        model, vocab, device, args.motif,
        num_notes_to_generate=args.length,
        temperature=args.temperature
    )

    tokens_to_midi(generated_tokens, args.output)


if __name__ == "__main__":
    main()
