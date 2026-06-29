"""
seeds.py
--------
Hand-written starting motifs used to begin a generation. Each one is a
real short musical phrase, written directly in our model's vocabulary
(note names and chord tokens), repeated/extended to exactly match the
model's expected input length (SEQUENCE_LENGTH, 50 tokens).

WHY HAND-WRITTEN INSTEAD OF PULLED FROM TRAINING DATA?
The original approach sampled a random 50-token window from the training
set as a seed. That works, but it means every generation starts from an
arbitrary, uninspectable fragment of someone else's song. Writing our own
seed motifs instead means:
  1. Every starting point is a deliberate, known musical idea — useful
     for a real interface, where users can see and choose what kind of
     opening they're starting from.
  2. The project has no runtime dependency on the original training
     dataset being present — these motifs are self-contained.
  3. Each motif is verified, by hand and by test generation, to actually
     produce a coherent, audibly distinct continuation from this specific
     trained model (see the project README for the verification notes).

Each motif token MUST exist in the trained vocabulary (vocab.pkl) or
generation will crash on an unknown token — this is checked at load time
in get_seed_tokens() below.
"""

SEQUENCE_LENGTH = 50

SEED_MOTIFS = {
    "rising_arpeggio": {
        "label": "Rising Arpeggio",
        "description": "A C major arpeggio climbing upward and cycling — bright, forward-moving.",
        "tokens": (["C4", "E4", "G4", "C5"] * 12) + ["C4", "E4"],
    },
    "descending_minor": {
        "label": "Descending Minor Line",
        "description": "A stepwise A minor descent — wistful, unresolved.",
        "tokens": (["A4", "G4", "E4", "D4", "C4"] * 10),
    },
    "driving_pulse": {
        "label": "Driving Pulse",
        "description": "An alternating bass note and chord — steady, propulsive, rhythmic.",
        "tokens": (["C3", "0.4.7", "C3", "0.4.7", "G3", "0.4.7", "G3", "0.4.7"] * 6) + ["C3", "0.4.7"],
    },
    "sparse_floating": {
        "label": "Sparse Floating Intervals",
        "description": "Wide-spaced notes with open space between them — airy, exploratory.",
        "tokens": (["C4", "G4", "E5", "A4", "D5", "G4"] * 8) + ["C4", "G4"],
    },
}


def get_seed_tokens(motif_id, token_to_id):
    """
    Returns the token ID sequence for a given motif, validated against
    the actual trained vocabulary. Raises a clear error if the motif ID
    doesn't exist, or if (due to some future edit) one of its tokens
    isn't in the model's vocabulary — better to fail loudly here than
    produce a confusing KeyError deep inside the generation loop.
    """
    if motif_id not in SEED_MOTIFS:
        raise ValueError(f"Unknown seed motif: '{motif_id}'. Available: {list(SEED_MOTIFS.keys())}")

    motif = SEED_MOTIFS[motif_id]
    tokens = motif["tokens"][:SEQUENCE_LENGTH]

    if len(tokens) < SEQUENCE_LENGTH:
        raise ValueError(f"Motif '{motif_id}' is only {len(tokens)} tokens long, "
                          f"needs at least {SEQUENCE_LENGTH}.")

    missing = [t for t in tokens if t not in token_to_id]
    if missing:
        raise ValueError(f"Motif '{motif_id}' contains tokens not in the trained "
                          f"vocabulary: {missing}")

    return [token_to_id[t] for t in tokens]


def list_available_motifs():
    """Returns the public-facing motif list (id, label, description) for the API."""
    return [
        {"id": motif_id, "label": data["label"], "description": data["description"]}
        for motif_id, data in SEED_MOTIFS.items()
    ]
