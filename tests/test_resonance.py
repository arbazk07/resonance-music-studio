import os

import pytest
from app import create_app, find_latest_checkpoint
from generate import compute_diversity_stats
from seeds import SEED_MOTIFS, SEQUENCE_LENGTH, get_seed_tokens, list_available_motifs


def test_seed_motifs_structure_and_validation():
    motifs = list_available_motifs()
    assert len(motifs) == len(SEED_MOTIFS)
    vocab = {}
    for motif in SEED_MOTIFS.values():
        for tok in motif["tokens"]:
            if tok not in vocab:
                vocab[tok] = len(vocab)

    for motif_id in SEED_MOTIFS:
        ids = get_seed_tokens(motif_id, vocab)
        assert len(ids) == SEQUENCE_LENGTH

    with pytest.raises(ValueError, match="Unknown seed motif"):
        get_seed_tokens("nonexistent_motif", vocab)

    with pytest.raises(ValueError, match="not in the trained"):
        get_seed_tokens("rising_arpeggio", {"C4": 0})


def test_diversity_stats_edge_cases():
    empty = compute_diversity_stats([])
    assert empty == {
        "total_notes": 0,
        "unique_tokens": 0,
        "repeat_percentage": 0.0,
        "longest_streak": 0,
    }

    constant = compute_diversity_stats(["C4", "C4", "C4", "C4"])
    assert constant["unique_tokens"] == 1
    assert constant["longest_streak"] == 4
    assert constant["repeat_percentage"] == 75.0

    varied = compute_diversity_stats(["C4", "E4", "G4", "C5"])
    assert varied["unique_tokens"] == 4
    assert varied["longest_streak"] == 1
    assert varied["repeat_percentage"] == 0.0


def test_find_latest_checkpoint(tmp_path):
    (tmp_path / "model_epoch_5.pt").write_bytes(b"")
    (tmp_path / "model_epoch_15.pt").write_bytes(b"")
    (tmp_path / "model_epoch_10.pt").write_bytes(b"")
    latest = find_latest_checkpoint(str(tmp_path))
    assert os.path.basename(latest) == "model_epoch_15.pt"


def test_api_generate_continue_and_path_traversal_guards(tmp_path):
    gen_dir = tmp_path / "generated"
    tok_dir = tmp_path / "tokens"

    def fake_generate(_m, _v, _d, motif_id, num_notes_to_generate=10, temperature=0.95):
        if motif_id not in SEED_MOTIFS:
            raise ValueError(f"Unknown seed motif: {motif_id}")
        return ["C4", "E4", "G4"] + ["D4"] * num_notes_to_generate

    def fake_continue(_m, _v, _d, existing, cutoff_index, num_notes_to_generate=10, temperature=0.95):
        return existing[:cutoff_index] + ["A4"] * num_notes_to_generate

    def fake_midi_writer(_tokens, out_path):
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "wb") as f:
            f.write(b"MThd\x00\x00\x00\x06")

    app = create_app(
        generated_dir=str(gen_dir),
        tokens_dir=str(tok_dir),
        generate_fn=fake_generate,
        continue_fn=fake_continue,
        midi_writer=fake_midi_writer,
        model_bundle=(None, {}, "cpu"),
    )
    client = app.test_client()

    # Health & motifs
    assert client.get("/api/health").status_code == 200
    assert len(client.get("/api/motifs").get_json()) == len(SEED_MOTIFS)

    # Validation errors on bad numeric types
    assert client.post("/api/generate", json={"temperature": "not-a-float"}).status_code == 400
    assert client.post("/api/generate", json={"length": True}).status_code == 400

    # Generate a track
    gen_resp = client.post(
        "/api/generate",
        json={"motif_id": "rising_arpeggio", "temperature": 0.9, "length": 50},
    )
    assert gen_resp.status_code == 200
    payload = gen_resp.get_json()
    track_id = payload["track_id"]
    midi_name = payload["filename"]

    # Serve MIDI & reject path traversal
    midi_resp = client.get(f"/api/midi/{midi_name}")
    assert midi_resp.status_code == 200
    assert midi_resp.data.startswith(b"MThd")
    assert client.get("/api/midi/..%2Fbackend%2Fapp.py").status_code in (400, 404)
    assert client.get("/api/midi/not_a_valid_name.mid").status_code == 400

    # Continue from valid track & reject traversal track_id
    assert (
        client.post(
            "/api/continue",
            json={"track_id": "../../etc/passwd", "cutoff_index": 5},
        ).status_code
        == 400
    )
    cont_resp = client.post(
        "/api/continue",
        json={"track_id": track_id, "cutoff_index": 3, "length": 20},
    )
    assert cont_resp.status_code == 200
    assert cont_resp.get_json()["branched_from"] == track_id
    assert cont_resp.get_json()["branched_at"] == 3
