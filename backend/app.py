"""
app.py
------
Flask backend for the generation studio. Three real capabilities:
  1. List available starting motifs (GET /api/motifs)
  2. Generate a new piece from a chosen motif (POST /api/generate)
  3. Regenerate everything after a chosen point in an existing piece
     (POST /api/continue) — the "click a point, branch from there" feature.

This file doesn't know anything about LSTMs, sampling, or token vocabularies
— it just calls into generate.py's functions and serves the result.
"""

import os
import json
import uuid
from flask import Flask, request, jsonify, send_from_directory, send_file
from flask_cors import CORS
from generate import (
    load_model_and_vocab,
    generate_from_motif,
    continue_from_tokens,
    tokens_to_midi,
    compute_diversity_stats,
)
from seeds import list_available_motifs

app = Flask(__name__)
CORS(app)

CHECKPOINT_DIR = "../data/checkpoints"
GENERATED_DIR = "../data/generated"
TOKENS_DIR = "../data/generated_tokens"

print("Loading trained model...")


def find_latest_checkpoint():
    checkpoint_files = [f for f in os.listdir(CHECKPOINT_DIR) if f.startswith("model_epoch_")]
    if not checkpoint_files:
        raise FileNotFoundError(f"No checkpoints found in {CHECKPOINT_DIR}/")
    latest = max(checkpoint_files, key=lambda f: int(f.replace("model_epoch_", "").replace(".pt", "")))
    return os.path.join(CHECKPOINT_DIR, latest)


checkpoint_path = find_latest_checkpoint()
model, vocab, device = load_model_and_vocab(checkpoint_path)
print("Model ready.")

os.makedirs(GENERATED_DIR, exist_ok=True)
os.makedirs(TOKENS_DIR, exist_ok=True)


def _save_track(tokens):
    """
    Saves a generated token sequence to both a playable MIDI file and a
    JSON file recording the raw tokens behind it. The JSON record is what
    makes "regenerate from this point" possible later — we can't recover
    exact note tokens by re-parsing the MIDI (multiple token encodings
    can produce identical-looking notes), so we keep the source-of-truth
    token list alongside the audio file.
    """
    filename_base = f"generated_{uuid.uuid4().hex[:10]}"
    midi_filename = f"{filename_base}.mid"

    tokens_to_midi(tokens, os.path.join(GENERATED_DIR, midi_filename))

    with open(os.path.join(TOKENS_DIR, f"{filename_base}.json"), "w") as f:
        json.dump(tokens, f)

    return filename_base, midi_filename


def _load_tokens(filename_base):
    token_path = os.path.join(TOKENS_DIR, f"{filename_base}.json")
    if not os.path.exists(token_path):
        return None
    with open(token_path, "r") as f:
        return json.load(f)


@app.route("/")
def serve_frontend():
    return send_from_directory("../frontend", "index.html")


@app.route("/<path:filename>")
def serve_static_files(filename):
    return send_from_directory("../frontend", filename)


@app.route("/api/motifs", methods=["GET"])
def motifs():
    """
    GET /api/motifs
    Returns the list of available starting motifs the user can choose
    from, e.g. [{"id": "rising_arpeggio", "label": "Rising Arpeggio", "description": "..."}]
    """
    return jsonify(list_available_motifs())


@app.route("/api/generate", methods=["POST"])
def generate():
    """
    POST /api/generate
    Expects: {"motif_id": "rising_arpeggio", "temperature": 0.95, "length": 300}
    Returns: {
        "track_id": "generated_<uuid>",     # use this for /api/continue later
        "filename": "generated_<uuid>.mid", # fetch via /api/midi/<filename>
        "stats": {...}
    }
    """
    data = request.get_json(silent=True) or {}
    motif_id = data.get("motif_id", "rising_arpeggio")
    temperature = float(data.get("temperature", 0.95))
    length = int(data.get("length", 300))

    temperature = max(0.3, min(temperature, 2.0))
    length = max(50, min(length, 600))

    try:
        tokens = generate_from_motif(
            model, vocab, device, motif_id,
            num_notes_to_generate=length,
            temperature=temperature
        )
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    track_id, midi_filename = _save_track(tokens)
    stats = compute_diversity_stats(tokens)

    return jsonify({
        "track_id": track_id,
        "filename": midi_filename,
        "temperature": temperature,
        "motif_id": motif_id,
        "total_tokens": len(tokens),
        "stats": stats
    })


@app.route("/api/continue", methods=["POST"])
def continue_track():
    """
    POST /api/continue
    Expects: {"track_id": "generated_abc123", "cutoff_index": 70, "temperature": 1.1, "length": 200}
    Keeps everything in the original track up to cutoff_index, and
    generates a brand new continuation from there.
    """
    data = request.get_json(silent=True) or {}
    track_id = data.get("track_id")
    cutoff_index = data.get("cutoff_index")
    temperature = float(data.get("temperature", 0.95))
    length = int(data.get("length", 200))

    if not track_id or cutoff_index is None:
        return jsonify({"error": "track_id and cutoff_index are required"}), 400

    existing_tokens = _load_tokens(track_id)
    if existing_tokens is None:
        return jsonify({"error": "Unknown track_id — that track may have expired or never existed."}), 404

    cutoff_index = max(1, min(int(cutoff_index), len(existing_tokens)))
    temperature = max(0.3, min(temperature, 2.0))
    length = max(20, min(length, 600))

    new_tokens = continue_from_tokens(
        model, vocab, device, existing_tokens, cutoff_index,
        num_notes_to_generate=length,
        temperature=temperature
    )

    new_track_id, midi_filename = _save_track(new_tokens)
    stats = compute_diversity_stats(new_tokens)

    return jsonify({
        "track_id": new_track_id,
        "filename": midi_filename,
        "branched_from": track_id,
        "branched_at": cutoff_index,
        "temperature": temperature,
        "total_tokens": len(new_tokens),
        "stats": stats
    })


@app.route("/api/midi/<filename>")
def serve_midi(filename):
    """
    Serves a previously generated MIDI file so the frontend's
    <midi-player> can fetch and play it via its src attribute.
    """
    filepath = os.path.join(GENERATED_DIR, filename)
    if not os.path.exists(filepath):
        return jsonify({"error": "File not found"}), 404
    return send_file(filepath, mimetype="audio/midi")


if __name__ == "__main__":
    app.run(debug=True, port=5002)
