"""
inspect_dataset.py
-------------------
Run this AFTER you've put some .mid files into data/midi/.

This script doesn't train anything — it just opens every MIDI file,
counts notes, and reports stats. Why do this first? Before training any
model, you should always understand your data: how many files do you
actually have, how long is each piece, what's the vocabulary size going
to be? Skipping this step and jumping straight to training is how people
end up debugging mysterious failures that were actually just "the dataset
folder was empty" or "half these files are corrupted."
"""

import os
from music21 import converter, note, chord

MIDI_DIR = "../data/midi"


def inspect():
    midi_files = [f for f in os.listdir(MIDI_DIR) if f.endswith((".mid", ".midi"))]

    if not midi_files:
        print(f"No MIDI files found in {MIDI_DIR}/")
        print("Download some from https://github.com/lucasnfe/vgmidi and place "
              "the .mid files there before running this script.")
        return

    print(f"Found {len(midi_files)} MIDI files.\n")

    all_elements = []  # every note/chord across the whole dataset, as strings
    successful = 0
    failed = 0

    for filename in midi_files:
        filepath = os.path.join(MIDI_DIR, filename)
        try:
            midi_stream = converter.parse(filepath)

            # A MIDI file can have multiple instrument "parts" (tracks).
            # For piano-only datasets like VGMIDI, we just flatten everything
            # into one sequence — we're not trying to separate melody from
            # harmony at this stage, just get a clean note sequence.
            elements_in_file = 0
            for element in midi_stream.flatten().notes:
                if isinstance(element, note.Note):
                    # A single note, e.g. "C4" (pitch C, 4th octave)
                    all_elements.append(str(element.pitch))
                elif isinstance(element, chord.Chord):
                    # A chord is multiple notes played together — we encode it
                    # as a dot-joined string of its note positions, e.g. "4.7.0"
                    # This keeps chords as a single "token" rather than losing
                    # the fact that these notes were meant to sound simultaneously.
                    all_elements.append(".".join(str(n) for n in element.normalOrder))
                elements_in_file += 1

            successful += 1

        except Exception as e:
            print(f"  Could not parse '{filename}': {e}")
            failed += 1

    vocabulary = sorted(set(all_elements))

    print(f"\nSuccessfully parsed: {successful}/{len(midi_files)} files")
    if failed:
        print(f"Failed to parse: {failed} files (corrupted or unsupported format)")
    print(f"Total notes/chords across all files: {len(all_elements)}")
    print(f"Unique vocabulary size: {len(vocabulary)}")
    print(f"\nSample of vocabulary: {vocabulary[:20]}")

    if len(all_elements) < 1000:
        print("\n  Heads up: under 1000 total notes is quite small for training. "
              "Consider adding a few more MIDI files if generation quality looks weak later.")


if __name__ == "__main__":
    inspect()
