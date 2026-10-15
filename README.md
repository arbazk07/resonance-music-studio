# Resonance - A Music Continuation Studio

An LSTM trained on video game soundtracks that doesn't just generate a
random clip — it grows a piece from a chosen starting motif, and lets you
**click anywhere in the result to branch a new continuation from that
exact point**, building an explorable tree of musical variations.

## What it does

- Pick one of four hand-written starting motifs (a rising arpeggio, a
  descending minor line, a driving pulse, or sparse floating intervals)
  — each a real, deliberate musical idea, not a random training snippet.
- Generate a full piece continuing from that motif, played and visualized
  in-browser as a piano roll.
- **Click any point on the piano roll** to discard everything after that
  point and generate a brand new continuation from there — the model
  picks a different path forward while everything before your click stays
  exactly as it was.
- Save tracks to a persistent library. Branches are visually connected to
  their parent track, so your library reads as a literal tree of musical
  ideas, not a flat list of disconnected clips.

## Why this design

A raw "generate random music at temperature X" demo doesn't give anyone
something to actually *do*. Reframing temperature as creative continuation
— starting from a real, chosen musical idea and branching from any point
in the result — turns the same underlying sampling mechanism into an
actual creative tool with a real interaction loop: generate, listen,
branch, compare, save.

## Tech stack

| Layer        | Tech                                                  |
|--------------|----------------------------------------------------------|
| Model        | PyTorch — 2-layer LSTM, ~1.07M parameters                 |
| Training data| [VGMIDI dataset](https://github.com/lucasnfe/vgmidi) (204 piano MIDI files), via `music21` |
| Backend      | Flask                                                      |
| Frontend     | HTML, CSS, vanilla JS, `html-midi-player` (Magenta.js)     |

## Project structure

```
resonance-music-studio/
├── backend/
│   ├── inspect_dataset.py   # one-off: parses MIDI files, reports vocab stats
│   ├── preprocess.py         # MIDI files -> integer training sequences (needs original MIDI files)
│   ├── model.py                # the MusicLSTM architecture
│   ├── train.py                 # training loop with checkpoint resume support
│   ├── seeds.py                   # 4 hand-written, vocabulary-verified starting motifs
│   ├── generate.py                 # motif-based generation + branch-from-point logic + MIDI export
│   ├── app.py                        # Flask API: /api/motifs, /api/generate, /api/continue
│   └── requirements.txt
└── frontend/
    ├── index.html              # Continuation Studio UI
    ├── style.css                 # botanical "growth" visual theme
    └── script.js                  # motif selection, click-to-branch, track library
```

## How it works

1. **Starting motifs** (`seeds.py`): rather than seeding generation with a
   random window pulled from the training set, each starting point is a
   short, hand-written, musically real phrase (e.g. a literal C major
   arpeggio for "Rising Arpeggio"), validated against the trained
   vocabulary at load time. This makes every generation's starting point
   a deliberate, inspectable choice instead of an arbitrary fragment.
2. **Generation** (`generate.py`): an embedding layer turns note IDs into
   dense vectors, a 2-layer LSTM processes the sequence, and a linear
   layer scores all 507 possible next notes. The next note is **sampled**
   from that distribution (not just the top prediction) to avoid the
   repetitive loops that greedy decoding produces. **Temperature** —
   exposed to the user as "creative freedom" — controls how sharp or flat
   that probability distribution is before sampling.
3. **Branch from any point** (`continue_from_tokens` in `generate.py`):
   the same sliding-window mechanism that generates a track from scratch
   also lets us truncate any existing track at a chosen index and
   generate a fresh continuation from there — the kept portion is
   preserved exactly; only what comes after the branch point is new. This
   was verified directly: the kept tokens of a branched track are
   byte-identical to the original up to the branch point, and diverge
   completely afterward.
4. **Click-to-branch** (`script.js`): every generated token is exactly
   0.5 seconds long in the exported MIDI, so a click's horizontal
   position on the piano roll converts to an exact token index with no
   guesswork — no separate "note timing API" needed.
5. **Track library**: saved tracks persist in the browser's localStorage.
   Any track that was created via branching is visually connected to its
   parent with a curved stem, so the library reads as a real lineage tree.

## Running it locally

```bash
cd backend
pip install -r requirements.txt
python app.py
```

Open `http://localhost:5002` in your browser. Configure `FLASK_DEBUG=true`
or `PORT=5002` via environment variables as needed.

## Running tests

```bash
pytest -v
ruff check backend/app.py backend/generate.py backend/seeds.py tests
```

## Recent Engineering Improvements

- Hardened `/api/midi/<filename>` and `/api/continue` against path traversal with strict `generated_<hex>` ID/filename validation.
- Added an injectable Flask app factory with lazy model loading, `GET /api/health`, and strict request numeric validation.
- Fixed empty-sequence `longest_streak` calculation in `compute_diversity_stats`, added positive-temperature guards, and added optional `top_k` sampling.
- Added offline `pytest` unit tests and GitHub Actions CI.

## Retraining from scratch

This package includes pretrained checkpoints (5, 10, and 15 epochs) and
the resulting vocabulary, so the app runs immediately without retraining.
**Retraining** (`train.py`) additionally needs the original 204 MIDI
files and `preprocess.py`'s output (`input_sequences.npy`,
`target_tokens.npy`) — these aren't included here to keep the
repository small, since the checkpoints already capture what training
produced. To retrain from scratch: download the
[VGMIDI dataset](https://github.com/lucasnfe/vgmidi)'s `labelled/midi`
folder into `data/midi/`, then run `preprocess.py` followed by `train.py`.

## Honest notes on model behavior

- Trained for 15 epochs on CPU; loss dropped from ~3.97 (epoch 1) to
  1.70 (epoch 15).
- Comparing checkpoints at the same temperature (0.95) showed an
  interesting, non-obvious result: **epoch 10 produced more melodic
  variety (42 unique tokens in a 200-note sample) than epoch 15 (21
  unique tokens)**, even though epoch 15 has the better training loss.
  A lower loss means the model is more *confident* in its top
  predictions, which at a fixed temperature can mean it explores less.
  Epoch 15 is used as the default since it's the better-trained model
  overall, but this tradeoff is worth knowing if generations ever feel
  too repetitive — a slightly earlier checkpoint may wander more.
- The model has no concept of song structure (verse/chorus, key
  changes, etc.) — it predicts one note at a time from local context, so
  longer generations can drift without ever forming a clear larger
  structure. This is an inherent limitation of this model size and
  approach, not a bug.
