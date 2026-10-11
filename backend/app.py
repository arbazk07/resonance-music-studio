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

import json
import os
import re
import uuid

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from generate import (
    compute_diversity_stats,
    continue_from_tokens,
    generate_from_motif,
    load_model_and_vocab,
    tokens_to_midi,
)
from seeds import list_available_motifs

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
DEFAULT_CHECKPOINT_DIR = os.path.join(BASE_DIR, "data", "checkpoints")
DEFAULT_GENERATED_DIR = os.path.join(BASE_DIR, "data", "generated")
DEFAULT_TOKENS_DIR = os.path.join(BASE_DIR, "data", "generated_tokens")

TRACK_ID_PATTERN = re.compile(r"^generated_[0-9a-f]{10}$")
MIDI_FILENAME_PATTERN = re.compile(r"^generated_[0-9a-f]{10}\.mid$")


def find_latest_checkpoint(checkpoint_dir: str = DEFAULT_CHECKPOINT_DIR) -> str:
    checkpoint_files = [
        f for f in os.listdir(checkpoint_dir)
        if f.startswith("model_epoch_") and f.endswith(".pt")
    ]
    if not checkpoint_files:
        raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}/")
    latest = max(
        checkpoint_files,
        key=lambda f: int(f.replace("model_epoch_", "").replace(".pt", "")),
    )
    return os.path.join(checkpoint_dir, latest)


def _parse_float(value, default: float, field_name: str) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'{field_name}' must be a number") from exc


def _parse_int(value, default: int, field_name: str) -> int:
    if value is None:
        return default
    if isinstance(value, bool):
        raise TypeError(f"'{field_name}' must be an integer")
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'{field_name}' must be an integer") from exc


def create_app(
    checkpoint_dir: str = DEFAULT_CHECKPOINT_DIR,
    generated_dir: str = DEFAULT_GENERATED_DIR,
    tokens_dir: str = DEFAULT_TOKENS_DIR,
    generate_fn=generate_from_motif,
    continue_fn=continue_from_tokens,
    midi_writer=tokens_to_midi,
    model_bundle=None,
) -> Flask:
    flask_app = Flask(__name__)
    CORS(flask_app)

    os.makedirs(generated_dir, exist_ok=True)
    os.makedirs(tokens_dir, exist_ok=True)

    state = {"bundle": model_bundle}

    def get_model_bundle():
        if state["bundle"] is None:
            ckpt = find_latest_checkpoint(checkpoint_dir)
            state["bundle"] = load_model_and_vocab(ckpt)
        return state["bundle"]

    def _save_track(tokens):
        filename_base = f"generated_{uuid.uuid4().hex[:10]}"
        midi_filename = f"{filename_base}.mid"

        midi_writer(tokens, os.path.join(generated_dir, midi_filename))
        with open(os.path.join(tokens_dir, f"{filename_base}.json"), "w", encoding="utf-8") as f:
            json.dump(tokens, f)

        return filename_base, midi_filename

    def _load_tokens(filename_base: str):
        if not isinstance(filename_base, str) or not TRACK_ID_PATTERN.match(filename_base):
            return None
        token_path = os.path.join(tokens_dir, f"{filename_base}.json")
        if not os.path.exists(token_path):
            return None
        with open(token_path, "r", encoding="utf-8") as f:
            return json.load(f)

    @flask_app.route("/")
    def serve_frontend():
        return send_from_directory(FRONTEND_DIR, "index.html")

    @flask_app.route("/<path:filename>")
    def serve_static_files(filename):
        return send_from_directory(FRONTEND_DIR, filename)

    @flask_app.route("/api/health", methods=["GET"])
    def health():
        return jsonify({
            "status": "ok",
            "model_loaded": state["bundle"] is not None,
            "motifs_count": len(list_available_motifs()),
        })

    @flask_app.route("/api/motifs", methods=["GET"])
    def motifs():
        return jsonify(list_available_motifs())

    @flask_app.route("/api/generate", methods=["POST"])
    def generate():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            data = {}

        motif_id = data.get("motif_id", "rising_arpeggio")
        if not isinstance(motif_id, str):
            return jsonify({"error": "'motif_id' must be a string"}), 400

        try:
            temperature = _parse_float(data.get("temperature"), 0.95, "temperature")
            length = _parse_int(data.get("length"), 300, "length")
        except (TypeError, ValueError) as e:
            return jsonify({"error": str(e)}), 400

        temperature = max(0.3, min(temperature, 2.0))
        length = max(50, min(length, 600))

        model, vocab, device = get_model_bundle()
        try:
            tokens = generate_fn(
                model,
                vocab,
                device,
                motif_id,
                num_notes_to_generate=length,
                temperature=temperature,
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
            "stats": stats,
        })

    @flask_app.route("/api/continue", methods=["POST"])
    def continue_track():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            data = {}

        track_id = data.get("track_id")
        raw_cutoff = data.get("cutoff_index")

        if not isinstance(track_id, str) or raw_cutoff is None:
            return jsonify({"error": "track_id and cutoff_index are required"}), 400

        if not TRACK_ID_PATTERN.match(track_id):
            return jsonify({"error": "Invalid track_id format"}), 400

        try:
            cutoff_index = _parse_int(raw_cutoff, 1, "cutoff_index")
            temperature = _parse_float(data.get("temperature"), 0.95, "temperature")
            length = _parse_int(data.get("length"), 200, "length")
        except (TypeError, ValueError) as e:
            return jsonify({"error": str(e)}), 400

        existing_tokens = _load_tokens(track_id)
        if existing_tokens is None:
            return jsonify({
                "error": "Unknown track_id — that track may have expired or never existed."
            }), 404

        cutoff_index = max(1, min(cutoff_index, len(existing_tokens)))
        temperature = max(0.3, min(temperature, 2.0))
        length = max(20, min(length, 600))

        model, vocab, device = get_model_bundle()
        new_tokens = continue_fn(
            model,
            vocab,
            device,
            existing_tokens,
            cutoff_index,
            num_notes_to_generate=length,
            temperature=temperature,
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
            "stats": stats,
        })

    @flask_app.route("/api/midi/<filename>")
    def serve_midi(filename):
        if not MIDI_FILENAME_PATTERN.match(filename):
            return jsonify({"error": "Invalid MIDI filename"}), 400
        filepath = os.path.join(generated_dir, filename)
        if not os.path.exists(filepath):
            return jsonify({"error": "File not found"}), 404
        return send_from_directory(generated_dir, filename, mimetype="audio/midi")

    return flask_app


app = create_app()


if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    port = int(os.environ.get("PORT", "5002"))
    app.run(debug=debug_mode, port=port)

