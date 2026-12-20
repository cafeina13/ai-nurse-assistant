# AI Nurse Assistant

A triage engine for Turkish ward patient requests. A patient types or says a short request at
the bedside ("nefes alamıyorum", "su alabilir miyim"); the engine sorts it into one of 28 cells
(category x urgency) so the nurse board shows emergencies first, each with a readable reason.
It sorts and flags; it never diagnoses, never advises patients and never asks them follow-up
questions. Synthetic data only; not validated by nurses.

This is a proof of concept on synthetic text: the labels follow our own guide and no nurse has checked
them. The final engine's blind numbers are **90.2%** and **88.2%** critical recall with about 3% false
criticals (below); the table is the first fresh set, blind when first scored, later used for development.

**Results** (first fresh test set, 420 texts; TF-IDF first engine):

| Engine | Critical recall | False criticals |
|---|---:|---:|
| This engine (TF-IDF + safety rules + protocol) | **96.1%** | 3.8% |
| Llama 3.1 8B, zero-shot | 61.8% | 3.1% |
| Llama 3.1 8B, few-shot (38 training examples) | 90.2% | 12.3% |
| Turkish Llama 8B (YTU Cosmos), few-shot | 89.2% | 12.6% |
| Dousery (Turkish medical triage model) | calls ~80% of all requests urgent | |

On that set, the same protocol over an ensemble of TF-IDF and two embedding models
(turkish-embedding-model, bge-m3) kept the critical recall with false criticals down to 2.5%. The demo
still runs the TF-IDF hybrid, which needs no GPU or large models.

**Negation and the second blind sets: a working baseline, room for improvement.** On a blind set
of contrast groups ("nefesim daralıyor" / "nefesim daralmıyor" / "daralmıştı, geçti"), every
engine with safety rules first ranked 34-47% of negated symptoms critical. The final engine
(fine-tuned BERTurk inside the protocol hybrid, negation training examples, negation-aware rules
and a veto: BERTurk, confirmed by a learned affirmed / negated / resolved model, may lower a
critical to soon) ranks 6.9% of negated requests critical on a second blind negation set, where
the first engine ranks 46.6% before and 29.3% after the negation work.
On a second blind general set written after all tuning, it catches **90.2%** of criticals (95%
interval 82-96%, resampling slots) with 3.1% false criticals: below the 95% target, and about the
same as the first engine (91.2%), so its gain is in negation. It caught 95.1% on the first fresh
set, which had guided development, but with 34 critical slots per set that drop is within chance.
On the same second set Llama 3.1 8B (zero-shot) catches 59.8% and Dousery still calls 82% of
requests ACİL. Given 38 worked examples from our training banks, Llama 3.1 8B and a Turkish-trained
8B catch about as many criticals (89.2% and 85.3%) but rank 13.5-13.8% of non-critical requests
critical, against 3.1%, with 73 times the parameters: 8.0 billion parameters against 111 million in the final
engine (BERTurk) and 0.7 million weights in the TF-IDF first engine; on negation they do as well or better (6.0% negated,
0.9-1.7% resolved) while missing more real criticals in the same groups (81-83% against 95%).
The veto is a separable module with a trade-off: it costs 2 of 102 real criticals (92.2% without
it) and spares 3 negated and 14 resolved requests a critical rank (9.5% and 18.1% without it).
It stays on, as frozen before blind scoring; a ward can switch it off, and the demo's log of the
nurse's "was it really critical?" answers would show in a pilot which setting serves that ward.
A third blind general set (624 texts, three times the critical slots, scored once on the frozen
weights) gives the final engine **88.2%** recall (83-93%) with 2.8% false criticals; few-shot Llama
3.1 8B and Turkish Llama 8B catch 81.7% and 78.8% with 11.9% and 14.1% false criticals (paired
slot bootstrap: our engine +6.5 and +9.5 points recall, -9 and -11 points false criticals).
Most misses are vague-but-alarmed requests and sudden confusion, both judgment-call lines in the grid.
Gemini-written training pairs for these two lines (`--with-boundary-bank`) raise recall on the old
sets afterwards (95.1/90.2/88.2% → 98.0/92.2/90.5%, 0.6-0.7 points more false criticals on the last two), mostly
on sudden confusion; not blind, since these sets' errors were studied first, so the final engine stays
as frozen until a new blind set.
After-the-fact checks (`python -m triage.posthoc`): the protocol brings 9-12 points of recall on the blind
sets, the 51 safety rules none on top of it, but they let about twice as many criticals ring; a lower
cutoff reaches 95% recall at 5.3% and 9.4% false criticals. One request takes about 120 ms in the final
engine and 5 ms in the first one on a laptop CPU (`triage/latency.py`).
**Known weakness:** rules and protocol match words, not meaning. Of 32 harmless requests written to share
words with the rules ("yastığım yere düştü", my pillow fell), the final engine ranks 25 critical and 20
would ring (`triage/lookalikes.py`), so false criticals on a real ward may well exceed 3%.
Details: docs/results.md 2.8-2.15 (`python -m triage.stats`).

**Voice** was tried with synthetic voices and Whisper only. Real ward audio (elderly, weak or
accented speech) will be much harder, so we make no claim about voice; it is future work.

- [docs/results.md](docs/results.md): every number, with the experiment record or command behind it
- [docs/report.md](docs/report.md): the full write-up (methods, discussion, limitations)
- [docs/literature.md](docs/literature.md): literature review (English and Turkish triage, nurse calls, negation)
- [docs/paper/](docs/paper/): the course paper in the journal template; edit `paper.md`, then
  `uv run python docs/paper/build.py --template <template.docx>` rebuilds `paper.docx` and
  `uv run --with reportlab --with pillow python docs/paper/build_pdf.py` rebuilds `paper.pdf` in the same layout
  (Windows Times New Roman fonts; tables and figures that do not fit move to the top of the next
  column); `docs/paper/figures.py` draws the figures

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
  specification, never our rules, protocol or errors. The first blind test set; it guided 13+
  variants, so it is no longer blind.
- `test/negation/`: 116 contrast groups (affirmed, negated, resolved) over 29 symptom topics,
  written blind by two Claude models (`opus.jsonl`, `sonnet.jsonl`). Scored once per
  configuration on 2026-12-14; a development set since then.
- `test/fresh_v2/`, `test/negation_v2/`: the second blind sets (420 and 348 texts), written by
  Claude Sonnet and Claude Haiku from the spec and slots stored beside them, after all tuning.
  Scored once, with settings fixed in advance.
- `train/gemini_negation/`, `dev/gemini_negation/`: Gemini-written contrast groups for training
  and for checking negation fixes (`uv run python -m wardgen.gemini_contrast`).
- `train/gemini_boundary/`, `dev/gemini_boundary/`: Gemini-written pairs, one message on each side
  of the soon/critical line for sudden confusion and vague alarm (`uv run python -m wardgen.gemini_boundary`).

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
# final engine A, replayed from BERTurk probabilities saved on Kaggle (evaluate --dump-probs):
uv run python -m triage.evaluate --with-tone-bank --with-negation-bank --veto 0.3 --status tfidf --final --blind-v2 --negation test/negation_v2 --model "hybrid-critical:replay:data/generated/probs/bert-bert-base-turkish-uncased-e4-lr3e-05"
uv run python -m compare.report data/generated/compare_fresh --with-tone-bank --model hybrid-critical:tfidf
```

The `compare.report` command needs the competitors' answers, which a Kaggle run downloads to
`data/generated/` (not in the repo). GPU work (embeddings, BERTurk, competitors, voice) runs
on Kaggle: `triage.kaggle_triage` (with `--dump-probs`, the pipeline then runs locally on the
saved probabilities through `replay:`),
`compare.kaggle_compare`, `voice.kaggle_job`.

## Tests

```sh
uv run pytest
```
