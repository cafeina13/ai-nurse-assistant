# AI Nurse Assistant

A triage engine for Turkish ward patient requests. A patient types or says a short request at
the bedside ("nefes alamıyorum", "su alabilir miyim"); the engine sorts it into one of 28 cells
(category x urgency) so the nurse board shows emergencies first, each with a readable reason.
It sorts and flags; it never diagnoses, never advises patients and never asks them follow-up
questions. Synthetic data only; not validated by nurses.

**Results** (fresh test set, 420 texts written blind to the design):

| Engine | Critical recall | False criticals |
|---|---:|---:|
| This engine (TF-IDF + safety rules + protocol) | **96.1%** | 3.8% |
| Llama 3.1 8B, zero-shot | 61.8% | 3.1% |
| Dousery (Turkish medical triage model) | calls ~80% of all requests urgent | |

Spoken by synthetic voices and transcribed with Whisper: 95.1% critical recall in clean audio,
94.6% with ward noise, 80.4% in hard audio.

The best engine so far puts the same protocol over an ensemble of TF-IDF and two embedding models
(turkish-embedding-model, bge-m3): same critical recall, false criticals down to 2.5%. The demo
still runs the TF-IDF hybrid, which needs no GPU or large models.

**Negation: reduced, not solved.** On a second blind test set of contrast groups ("nefesim
daralıyor" / "nefesim daralmıyor" / "daralmıştı, geçti"), every engine first ranked 35-47% of
negated symptoms critical. Gemini-written negation examples for training and negation-aware rules
(a negative suffix or "yok/geçti" right after a red-flag phrase stops it) cut this to 6.0% for
fine-tuned BERTurk and 10.3% for the hybrid BERTurk engine, which keeps 96.9% critical recall.
BERTurk alone meets the 5% limit but catches only 89% of criticals. Details: docs/results.md 2.8.

- [docs/results.md](docs/results.md): every number, with the experiment record or command behind it
- [docs/report.md](docs/report.md): the full write-up (methods, discussion, limitations)
- [docs/literature.md](docs/literature.md): literature review (English and Turkish triage, nurse calls, negation)
- [docs/paper/](docs/paper/): the course paper in the journal template; edit `paper.md`, then
  `uv run python docs/paper/build.py --template <template.docx>` rebuilds `paper.docx`

## Setup

```sh
uv sync
```

## Module 0: synthetic ward

Generate a ward and a day of calls, then replay it on a simulated clock:

```sh
uv run python -m wardgen data/generated/ward.db --seed 42 --days 1
uv run python -m backend.replay data/generated/ward.db --speed 3600   # one simulated hour per second
```

Add `--textbank data/textbank/train/gemini` to use varied request texts instead of one
example phrase per topic.

Text banks (`data/textbank/`) hold Turkish wordings per grid cell, topic and speaker:

- `train/gemini/`: 5,600 texts written by Gemini, for training. Rebuild or extend with
  `uv run python -m wardgen.gemini_fill` (needs `GEMINI_API_KEY` in `.env`; resumable).
- `test/claude/`: 560 texts written by Claude, for testing. A different model than training,
  so a classifier cannot score well by learning one generator's style.
- `train/gemini_tone/`: 956 calm criticals and panicky non-criticals, so tone stops
  standing in for urgency.
- `test/tone/`: the same idea as a test (54 texts).
- `test/fresh/`: 420 texts written by a separate model instance that saw only the slot
  specification, never our rules, protocol or errors. The final test set.
- `test/negation/`: 116 contrast groups (affirmed, negated, resolved) over 29 symptom topics,
  written blind by two Claude models (`opus.jsonl`, `sonnet.jsonl`). Scored once, never tuned on.
- `train/gemini_negation/`, `dev/gemini_negation/`: Gemini-written contrast groups for training
  and for checking negation fixes (`uv run python -m wardgen.gemini_contrast`).

Every number in `data/config/ward.yaml` is a labeled assumption. The request grid (categories, urgency
levels and example topics per cell) lives in `data/config/grid.yaml`.

## Demo: patient page and live nurse board

```sh
uv run uvicorn backend.app:app --port 8000
```

- Nurse board: http://localhost:8000/board
- Patient page: http://localhost:8000/patient (open it in a second window or on a phone)

Each start builds a fresh synthetic ward. "Vardiyayı oynat" on the board replays a 24-hour
shift through the same triage pipeline (×600 = 10 simulated minutes per second), using the
Claude-written test texts the model never trained on. Critical requests top the queue; only
confident ones beep. Completing a critical asks whether it really was critical.

## Evaluation

```sh
uv run python -m triage.evaluate --final --with-tone-bank --model hybrid-critical:tfidf
uv run python -m triage.evaluate --with-tone-bank --with-negation-bank --negation dev/gemini_negation --model hybrid-critical:tfidf   # negation dev set
uv run python -m triage.evaluate --with-tone-bank --with-negation-bank --negation --model hybrid-critical:tfidf   # blind negation set (once)
uv run python -m triage.evaluate --with-tone-bank --negation --no-rules --model tfidf   # the model on its own
uv run python -m triage.evaluate --with-tone-bank --negation --plain-rules --model tfidf   # rules without the negation check
uv run python -m compare.report data/generated/compare_fresh --with-tone-bank --model hybrid-critical:tfidf
```

The `compare.report` command needs the competitors' answers, which a Kaggle run downloads to
`data/generated/` (not in the repo). GPU work (embeddings, BERTurk, competitors, voice) runs
on Kaggle: `triage.kaggle_triage`,
`compare.kaggle_compare`, `voice.kaggle_job`.

## Tests

```sh
uv run pytest
```
