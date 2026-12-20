# Results: a Turkish triage engine for ward patient requests

This is the backbone of the course report ("AI in Healthcare"). Every number below names the
record it comes from, so it can be checked and reproduced. Dates: all runs 2026-10-15.

**The task.** A patient (or companion) on a ward presses a button or types a short Turkish
request. The engine puts it in one *cell* of a grid (category x urgency, e.g.
`breathing/critical`) so the nurse board can order the queue. The engine orders and flags; it
never makes a clinical decision, never diagnoses, and never asks the patient follow-up
questions.

**The headline.** On a test set written independently of our development (the *fresh* set,
420 texts), our hybrid engine catches **96.1%** of critical requests with **3.8%** false
criticals. The two existing engines we could run score 61.8% (Llama 3.1 8B, zero-shot) and
"everything is urgent" (Dousery, a Turkish medical model that calls about 80% of all requests
ACİL). Read this with the caveats in section 6: the grid, the labels and the data are ours.

**Negation (2026-12-14, section 2.8).** A blind negation test set showed that every engine
ranked 35-47% of negated symptoms ("bayılmadı", did not faint) as critical. A negation training
bank and negation-aware rules cut this to 6.0% for fine-tuned BERTurk and 10.3% for the hybrid
BERTurk engine, with critical recall unchanged; no engine yet meets both the recall target and
the negation limit.

---

## 1. Methods

### 1.1 The grid (`data/config/grid.yaml`)
12 categories (breathing, pain, neuro, other_symptom, fall_injury, physical_help,
comfort_supplies, medication, equipment, information, emotional, unclear) and the urgency
levels each can have, 28 cells in all, with 70 example topics that steer the generator. Topic
weights are an assumption shaped by the request ranking in Tzeng 2010 (bathroom help > pain
medication > IV/pump problems > personal help > repositioning). **Not validated by a nurse.**

### 1.2 Data (all synthetic, approved by the professor)

| Bank | Texts | Written by | Use |
|---|---:|---|---|
| `train/gemini` | 5,600 | Gemini, filling grid slots (`data/wardgen/gemini_fill.py`) | training; 20% per slot held out as **dev** |
| `train/gemini_tone` | 956 | Gemini with `--tone calm` (320 calm criticals) / `--tone panicky` (636 panicky non-criticals) | training only |
| `test/claude` | 560 | Claude (a different model family) | test |
| `test/tone` | 54 | Claude: 28 calm criticals, 26 panicky non-criticals | test of the tone shortcut |
| `test/fresh` | 420 | a clean Claude sub-agent that saw only the slot spec (no rules, protocol, errors), one calm / neutral / urgent text per slot | **final test** |

Slots cover speaker (patient / companion), register, spelling (with and without Turkish
letters, typos) and patient context (e.g. cannot walk alone).

### 1.3 The engine (`triage/`)
Layers, in order (`triage/pipeline.py`):

1. **Buttons**: a pressed button (e.g. "Ağrı", "Tuvalet") gives the category directly.
2. **Model**: a classifier gives the cell with a confidence.
3. **Safety rules** (`data/config/safety_phrases.yaml`, 51 rules): red-flag phrases ("nefes
   alamıyorum", "bayıldı", "kan kusuyor") force critical. Rules always win, and only raise.
   Options `not_after`, `unless`, `unless_in_match` stop false hits such as negations.
4. **Patient context**: a routine toilet request from a patient who cannot walk alone becomes
   soon.
5. **Flags**: `uncertain` (low confidence, shown as "Emin değil — kontrol edin") and
   `interrupt` (only a confident critical plays a sound: *order generously, interrupt
   carefully*).

Text is folded first (`triage/normalize.py`: lower case, Turkish letters to ASCII), so
"nefes alamıyorum" and "nefes alamiyom" meet.

**Models tried** (`triage/models.py`, `make_model`):
- **TF-IDF**: character 2-5 + word 1-2 grams, logistic regression, C = 10.
- **Frozen embeddings** + logistic regression: multilingual-e5-base / large, bge-m3,
  trmteb/turkish-embedding-model (chosen from TR-MTEB).
- **Protocol** (`triage/protocol.py`, `data/config/protocol.yaml`): no training. 59 facts
  (regex patterns, e.g. `vomit`, `dark_vomit`, `breath`) and 47 ordered lines
  ("vomit + (blood / dark_vomit) -> other_symptom/critical"); the first line that holds
  decides. A nurse can read and correct it, and every decision names its line and facts, which
  the board shows in Turkish ("protokol: kusma + koyu kusmuk").
- **Hybrid** = classifier + protocol, four ways of combining them (`HybridModel`):
  `raise` (higher urgency wins), `critical` (the classifier decides, but a protocol critical
  line overrides it), `protocol` (the protocol decides whenever a specific line matches),
  `both` (`critical`, plus a weak model critical yields to a non-critical protocol line).
  A critical found only by the protocol gets confidence 0.6: it tops the queue but does not
  interrupt.

The mode was chosen on **dev only**; the test sets were run once with the chosen mode.

### 1.4 Competitors (`compare/`)
Run on Kaggle (T4 x2) on the same texts (`compare/prompts.py`):
- **Dousery** (`dousery/turkish-medical-triage-llama3-gguf`, `unsloth.Q4_K_M.gguf`): a Turkish
  medical triage model. It gets the raw message with the system prompt from its model card and
  answers "LEVEL: advice". Its levels are mapped two ways (ACİL = critical, ACİL = soon), so the
  result's dependence on that choice is visible (`compare/report.py`).
- **Llama 3.1 8B Instruct**, zero-shot. Its (English) system prompt gives what a human labeler
  gets: every cell's meaning, example topics and the hard-case rules; it answers JSON
  `{category, urgency}`.

All engines are scored on the one scale they all produce: urgency (critical / soon / routine).

### 1.5 Voice (`voice/`)
No real recordings were available, so test texts were spoken by TTS voices (Drifting, Piper
dfki, Piper "Merve" (a voice the author trained), MMS-tur) and degraded three ways (`clean`,
`ward` = ward noise, `hard` = noise + reverb + low bandwidth; `voice/audio.py`). They were
transcribed with faster-whisper on Kaggle, and triage ran on the original text and on the
transcript, so the drop between the two is what speech to text costs (`voice/report.py`).

### 1.6 Metrics
**Critical recall comes first** (a missed critical is the worst error). Also: false critical
rate (non-criticals flagged critical), under-triage (any level too low), critical -> routine,
false interrupts, urgency accuracy, cell accuracy.

---

## 2. Text results

### 2.1 Development history (dev = 20% of `train/gemini`, n = 1,120)

| Step | Crit. recall | False crit. | Cell acc. | Record |
|---|---:|---:|---:|---|
| TF-IDF + rules | 94.5% | 3.8% | 88.1% | `experiments/20261015-154418_*` |
| ... rules alone | 55.5% | | | same |
| TF-IDF + rules + tone bank | 94.1% | 5.5% | 86.7% | `20261015-222913_*_tone` |
| Protocol alone, first draft | 64.3% | 4.8% | 62.3% | `20261015-222528_protocol` |
| Protocol alone, revised | 73.9% | 5.5% | 68.5% | `20261015-222734_protocol` |
| Hybrid `raise` | 96.0% | 7.4% | 82.3% | `20261015-222825_*` |
| **Hybrid `critical`** (chosen) | **96.0%** | 7.4% | **85.6%** | `20261015-222833_*` |
| Hybrid `protocol` | 82.0% | 5.7% | 74.4% | `20261015-222840_*` |
| Hybrid `both` (rejected) | 92.7% | 6.6% | 85.2% | `20261015-230541_*` |

`critical` and `raise` tie on critical recall; `critical` keeps the classifier's cell for
everything else, so cell accuracy is 3 points higher. `both` bought under one point fewer
false alarms for 3.3 points of critical recall, so it was rejected.

### 2.2 Embeddings vs TF-IDF (all with the tone bank, `20261015-1820*` and `-1822*`)

| Model | Dev crit. | Claude test crit. | Claude false crit. | Claude cell acc. |
|---|---:|---:|---:|---:|
| TF-IDF | 94.1% | 86.8% | 8.5% | 73.4% |
| turkish-embedding-model | 94.8% | 86.8% | 6.4% | 76.1% |
| bge-m3 | 94.1% | 85.3% | 5.9% | 73.4% |
| multilingual-e5-large | 93.4% | 83.8% | 8.7% | 72.1% |
| multilingual-e5-base | 91.9% | 86.8% | 10.1% | 66.2% |

Frozen embeddings only **tie** TF-IDF on critical recall. They miss *different* texts,
though (only 6 of about 40 missed criticals were shared), which points to ensembles as future
work.

### 2.3 The tone shortcut and the tone bank
Our first model had learned "panicky wording = critical". Without tone training, a calm
"annemin dudakları morardı" was easy to miss, and an excited "ACİL battaniye lazım!" was
flagged critical.

| `test/tone` | TF-IDF, no tone bank | TF-IDF + tone bank | Hybrid + tone bank |
|---|---:|---:|---:|
| Calm criticals: critical recall (n = 28) | 82.1% (model alone 64.3%) | 89.3% | **100%** |
| Panicky non-criticals: false critical (n = 26) | 26.9% | **0%** | 0% |

Records: `20261015-210340` (no tone bank) vs `20261015-210349` / `-222922`. The price: false
criticals on the Claude test rose from 5.7% to 8.5%.

### 2.4 The contamination problem, and the fresh set
The protocol's first draft was written **after** seeing which `test/claude` criticals every
model missed ("kahve telvesi gibi kusmuk", "simsiyah dışkı", fever + confusion, ...). Its
`test/claude` score (hybrid 94.8% vs TF-IDF 86.8%, `20261015-222922`) is therefore
optimistic. To get an honest number, a fresh sub-agent wrote `test/fresh` from the slot spec
alone, without ever seeing our rules, protocol, errors or test texts. **Nothing was tuned on
it.**

| `test/fresh` (n = 420), `evaluate.py` | TF-IDF + rules | Hybrid `critical` + rules |
|---|---:|---:|
| Critical recall | 89.2% | **96.1%** |
| ... calm / neutral / urgent | 85.3 / 85.3 / 97.1% | 94.1 / 94.1 / 100% |
| False critical | 3.5% | 4.7% |
| Under-triage | 6.2% | 4.5% |
| False interrupts | 0% | 0% |
| Cell accuracy | 86.4% | 87.1% |

Records: `20261015-224242` (TF-IDF), `20261015-224251` (hybrid). The gain held on texts
nobody had seen: about 7 points of critical recall for about 1 point of false criticals. So the
protocol adds real knowledge, not just patches for known test errors.

### 2.5 Head to head with existing engines (the main result)
Urgency scale, `test/fresh`, all 420 texts answered by every engine. Ours is trained on all of
`train/gemini` + `train/gemini_tone` (no dev hold-out), which is why its numbers differ
slightly from 2.4 (false critical 3.8% here vs 4.7% there). Reproduce:
`python -m compare.report data/generated/compare_fresh --with-tone-bank --model hybrid-critical:tfidf`.

| Engine | Crit. recall | False crit. | Under-triage | Urgency acc. | Cell acc. |
|---|---:|---:|---:|---:|---:|
| **Ours** (hybrid `critical` + rules, tone bank) | **96.1%** | 3.8% | **5.0%** | **90.5%** | **87.1%** |
| Llama 3.1 8B zero-shot | 61.8% | 3.1% | 10.2% | 73.1% | 58.3% |
| Dousery, ACİL = critical | 100% | 74.8% | 1.2% | 42.1% | n/a |
| Dousery, ACİL = soon | 2.9% | 0% | 24.8% | 50.7% | n/a |

By tone (critical recall, ours vs Llama): calm 94.1% vs 52.9%, neutral 94.1% vs 58.8%,
urgent 100% vs 73.5%. Llama's misses track tone: a calmly stated emergency is the case it
loses most.

**Dousery** called 337 of 420 requests ACİL, 78 NORMAL and only 3 ÇOK ACİL. It does not sort:
whichever mapping you choose, it either floods the board with criticals or misses almost all
of them. It also writes diagnoses and tells patients to call 112. On the earlier 614-text run,
it suggested a diagnosis in 298 answers and said to call 112 in 393. Both break our core
principle (sort, never decide), and both are unsafe for a patient-facing device.

Earlier run on `test/claude` + `test/tone` (614 texts, TF-IDF + rules + tone bank, before the
protocol existed): ours 86.0% critical recall / 7.3% false critical, Llama 52.9% / 5.0%,
full-cell accuracy 76.7% vs 46.3% (`data/generated/compare`).

### 2.6 BERTurk and ensembles (Kaggle T4, `python -m triage.kaggle_triage`)
**BERTurk** (`dbmdz/bert-base-turkish-*`) fine-tuned end to end (`BertModel`: 4 epochs, lr
3e-5, batch 32, balanced class weights; settings fixed before any run). **Ensembles**
(`EnsembleModel`) average the members' cell probabilities with equal weights. Same splits as
2.4 (`evaluate.py`, dev held out), with rules on top in every row.

| Model | Dev crit. | Fresh crit. | Fresh false crit. | Fresh under-triage | Fresh urg. acc. | Fresh cell acc. |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF | 94.1% | 89.2% | 3.5% | 6.2% | 90.2% | 86.4% |
| BERTurk cased | 93.4% | 87.2% | 2.8% | 4.5% | 92.1% | 90.5% |
| BERTurk uncased | 93.0% | 88.2% | 1.9% | 4.5% | 93.1% | 91.0% |
| BERTurk 128k cased | 93.8% | 89.2% | 3.8% | 4.0% | 92.4% | 89.5% |
| Ens. TF-IDF + turkish-emb | 94.1% | 91.2% | 1.9% | 4.5% | 93.1% | 90.7% |
| Ens. TF-IDF + bge-m3 | 95.6% | 89.2% | 1.3% | 4.0% | 94.8% | 91.9% |
| Ens. TF-IDF + turkish-emb + bge-m3 | 95.6% | 90.2% | 1.3% | 3.8% | 94.5% | 92.9% |
| *Hybrid `critical` over:* | | | | | | |
| TF-IDF (2.4, the demo engine) | 96.0% | 96.1% | 4.7% | 4.5% | 91.0% | 87.1% |
| BERTurk cased | 93.8% | 94.1% | 4.1% | 2.9% | 92.9% | 91.2% |
| BERTurk 128k cased | 94.1% | 95.1% | 5.0% | 2.6% | 92.9% | 90.0% |
| Ens. TF-IDF + turkish-emb | 96.0% | 96.1% | 3.1% | 3.3% | 93.3% | 91.0% |
| **Ens. TF-IDF + turkish-emb + bge-m3** | **96.7%** | **96.1%** | **2.5%** | **2.4%** | **95.0%** | **93.3%** |

Records: `experiments/20261015-2302*` to `-2322*` (`bert-*`, `ens(*`, `hybrid-critical(bert*`,
`hybrid-critical(ens(*`).

- **New best: the hybrid over the three-model ensemble.** Same critical recall on the fresh
  set as the demo engine (96.1%), but false criticals nearly halved (4.7% -> 2.5%),
  under-triage nearly halved (4.5% -> 2.4%), and cell accuracy up 6 points (87.1% -> 93.3%).
  It is also the best on dev (96.7%), so choosing it does not depend on the fresh numbers.
  The dev margin is small, though: 96.7% vs 96.0% is about two of 272 dev criticals.
- **BERTurk is the more careful model, not the more sensitive one.** Alone, it gets more cells
  right than TF-IDF (up to 91.0% vs 86.4%) with fewer false criticals, but it catches no more
  criticals (87-89% vs 89.2%). Inside the hybrid it stays slightly below the TF-IDF hybrid on
  critical recall. Uncased beat cased; the 128k vocabulary helped critical recall most.
- **Ensembles do what 2.2 predicted.** TF-IDF and the embedding models miss different texts,
  so averaging them gives fewer false criticals and higher accuracy than any member alone.
- **The fresh set is wearing out.** Thirteen variants have now been scored on it. Every choice
  above was made on dev, but the more often the fresh set is looked at, the less it stays a
  blind test. A new blind set should come before any further tuning.
- **Cost for the demo:** the ensemble needs two embedding models (bge-m3 is about 2.2 GB) and
  torch on the laptop, against TF-IDF's few megabytes. The demo still runs the TF-IDF hybrid.

### 2.7 Negation: a probe, not a test (2026-12-14)
Negated requests are almost absent from the data. A rough pattern search (negated symptom
verbs, "ağrım yok/geçti", "rahat nefes alıyor") finds about 78 such texts in `train/gemini`, all
non-critical, and about 6 of 420 in `test/fresh`, none critical. So no score above measures
negation, the one place where a pretrained model such as BERTurk should beat n-grams.

Probe: the demo engine (hybrid `critical` + TF-IDF + rules, trained on `train/gemini` +
`train/gemini_tone`) on hand-written pairs. TF-IDF alone gave the same cells.

| Affirmed | Cell | Negated / better | Cell |
|---|---|---|---|
| nefesim daralıyor | breathing/soon | nefesim daralmıyor | **breathing/critical** |
| nefes alamıyorum | breathing/critical | nefes alabiliyorum, sadece su istiyorum | breathing/routine |
| babam nefes alamıyor | breathing/critical | babam rahat nefes alıyor | breathing/soon |
| göğsüm sıkışıyor | pain/critical | göğsüm sıkışmıyor artık | **pain/critical** |
| göğsümde baskı var | pain/critical | göğsümde baskı yok, sadece üşüyorum | **pain/critical** |
| annem bayıldı | neuro/critical | annem bayılmadı ama başı dönüyor | **neuro/critical** |
| dudakları morardı | breathing/critical | dudakları morarmadı, rengi iyi | **breathing/critical** |
| konuşamıyor, ağzı kaydı | neuro/critical | konuşuyor, ağzı kaymadı | **neuro/critical** |
| kan kusuyorum | fall_injury/critical | kusmuyorum ama midem bulanıyor | other_symptom/soon |
| ağrım çok kötü dayanamıyorum | pain/soon | ağrım yok, sadece uyuyamıyorum | emotional/routine |

Six of ten negated texts stay critical (bold). The worst is the first pair, which is
inverted: the negation suffix in "daralmıyor" shares n-grams with the critical "alamıyor".
These are false alarms, not misses, which the design accepts (a false alarm costs a walk), but an
inverted pair is the kind of error that teaches a nurse to distrust the board. (Whether
"nefesim daralıyor" itself should be soon or critical is a labeling question: the grid says
critical only when breathlessness is getting *rapidly* worse.)

This led to the negation test set and the fix in 2.8.

### 2.8 Negation: blind test, negation bank and negation-aware rules (2026-12-14)

**Data.**
- `test/negation` (blind, 348 texts): 116 contrast groups over 29 critical and soon symptom
  topics. Each group is one request three ways: *affirmed* (happening), *negated* (not
  happening) and *resolved* (over). Claude Opus wrote half and Claude Sonnet the other half,
  from the grid and a slot list only, as sub-agents that never saw our rules, protocol, errors
  or other test sets. Scored once per configuration.
- `train/gemini_negation` (1,146 texts, 383 groups) and `dev/gemini_negation` (381 texts, 127
  groups): Gemini 3.5 Flash-Lite, `data/wardgen/gemini_contrast.py`, disjoint texts. Three
  negated texts Gemini labeled critical ("kan kusmuyor, gayet iyi") were dropped from the bank.
  All fixes were checked on the dev set only.

**Metrics.** Negated → critical and resolved → critical (the share ranked critical; reported
separately, see below), how many of those beep, and inversions (a negated or resolved twin
ranked above its affirmed request). Done-when limits: ≤5% negated or resolved ranked critical,
≤2% inversions, plus critical recall ≥95% on the affirmed texts.

**Three changes.**
1. *Negation bank*: `--with-negation-bank` adds `train/gemini_negation` to training.
2. *Negation-aware rules* (`triage/rules.py`): a rule match is skipped when the phrase is
   negated by a suffix right after the stem (bayıl-ma-dı, morar-mı-yor, typed "-mıyo") or by a
   word right after it (yok, değil, geçti, düzeldi, kalmadı; one filler such as "durumu" or
   "falan" may come between). Phrases that are negative themselves ("nefes alamı", "uyanmı") are
   exempt, as is the tag question "değil mi". Nominal forms stay affirmative ("bayılma
   geçirdi", "bayılmak üzere"). Breathing, pain and neuro rules also stop when the message says
   the problem has passed (the protocol's `passed` fact); falls, bleeding and self-harm stay
   critical, as in the protocol. `--plain-rules` reproduces the old behavior.
3. *Protocol*: facts get the same negation check; `breath_stopped` no longer reads "nefes ...
   yok" (where "yok" belongs to another word) or "durumda"; the choking, swelling and confusion
   critical lines stop when the problem has passed, like the breathing and chest-pain lines.

**Dev set** (`dev/gemini_negation`, records `20261214-2034*` to `-2055*`, `-1749*` to `-1752*`):

| Engine | Critical recall | Negated → critical | Resolved → critical |
|---|---:|---:|---:|
| TF-IDF, old rules, no bank | 93.8 | 27.6 | 29.9 |
| TF-IDF, bank, old rules | 93.8 | 16.5 | 25.2 |
| TF-IDF, bank, new rules | 93.8 | 3.9 | 12.6 |
| TF-IDF, bank, no rules | 89.1 | 1.6 | 0.8 |
| Hybrid TF-IDF, bank, new rules and protocol | 95.3 | 4.7 | 12.6 |
| BERTurk uncased, bank, new rules | 92.2 | 3.1 | 11.8 |
| BERTurk 128k, bank, new rules | 93.8 | 3.9 | 11.8 |
| Ensemble, bank, new rules | 93.8 | 3.9 | 12.6 |

On the dev set every engine reached the negation limit. The dev set and the bank were written by
the same model, which made this optimistic (below).

**Blind set** (`test/negation`; before: `20261214-1559*` to `-1603*`, `-1856*`; after:
`20261214-1758*` to `-1804*`, `-2056*`). Rules on:

| Engine | Critical recall | Negated → critical (before → after) | Resolved → critical (before → after) | Negated that beep (after) | Fresh recall / false criticals (after) |
|---|---:|---|---|---:|---|
| TF-IDF | 95.3 | 45.7 → 24.1 | 30.6 → 13.9 | 6.0 | 90.2 / 2.5 |
| BERTurk uncased | 92.2 | 34.5 → **6.0** | 24.1 → 13.0 | 0.0 | 90.2 / 2.2 |
| BERTurk 128k | 96.9 → 92.2 | 40.5 → 9.5 | 24.1 → 12.0 | 0.9 | 87.2 / 1.6 |
| Ensemble | 93.8 | 39.7 → 21.6 | 25.9 → 13.9 | 1.7 | 91.2 / 1.3 |
| Hybrid TF-IDF | 96.9 | 47.4 → 28.4 | 32.4 → 17.6 | 6.0 | 96.1 / 3.8 |
| **Hybrid BERTurk uncased** | 96.9 | 40.5 → **10.3** | 25.9 → 16.7 | 1.7 | 95.1 / 3.5 |
| Hybrid BERTurk 128k | 96.9 | 45.7 → 13.8 | 26.9 → 16.7 | 2.6 | 94.1 / 2.8 |
| Hybrid ensemble | 96.9 | 44.0 → 25.0 | 28.7 → 16.7 | 2.6 | 96.1 / 2.5 |

Models alone (no rules, no protocol; `20261214-1813*` to `-1828*`, `-1916*`, `-2100*`):

| Model alone | Critical recall (no bank → bank) | Negated → critical | Resolved → critical |
|---|---|---|---|
| TF-IDF | 89.1 → 90.6 | 37.9 → 24.1 | 18.5 → 4.6 |
| BERTurk uncased | 89.1 → 89.1 | 20.7 → **4.3** | 8.3 → **2.8** |
| BERTurk 128k | 93.8 → 90.6 | 28.4 → 7.8 | 10.2 → 1.8 |
| Ensemble | 85.9 → 85.9 | 32.8 → 20.7 | 13.9 → 5.6 |

Inversions after the fix were 0-1.7%, within the 2% limit, except the hybrid TF-IDF on negated
texts (2.6%); before the fix they reached 4.3% (TF-IDF alone).

**What this shows.**
- *Negation was missing from the training data, not beyond the models.* Before the bank,
  BERTurk already ranked fewer negated texts critical than TF-IDF (20.7% vs 37.9% alone), and
  with the bank, fine-tuned BERTurk alone meets both negation limits on the blind set (4.3%
  negated, 2.8% resolved). TF-IDF learned Gemini's phrasings of negation but not Claude's
  (3.9% on the dev set, 24.1% blind); BERTurk generalized across writers. This answers the
  question of why BERTurk did not beat the ensemble in 2.6: the general test sets had almost no
  negation.
- *The rules are no longer the problem.* For TF-IDF, negated → critical is 24.1% with or
  without rules; of the hybrid TF-IDF's 33 negated false criticals, 31 come from the model or
  protocol and 2 involve a rule. Before the fix, rules alone flagged about 27% of negated texts.
- *Recall and negation still pull apart.* The best negation numbers come from BERTurk alone,
  whose critical recall is 89%. Rules and protocol lift recall to 96.9% but bring negated
  criticals back to 10.3% (hybrid BERTurk uncased). No configuration meets both limits yet; the
  protocol's facts are the next place to look, and that needs a new blind set to claim.
- *Same-writer dev sets flatter.* Every engine looked solved on the Gemini dev set (3-5%) and
  was not on the Claude blind set. A classifier can tell which language model wrote a text
  (Sun et al. 2025, see `docs/literature.md`), and TF-IDF in particular leans on such style.
- *Resolved is partly by design.* Falls, vomited blood and self-harm statements stay critical
  after the patient says they are over, by our rules and protocol, so resolved → critical cannot
  reach 0. We therefore report negated and resolved separately.
- *Cost on the regular sets.* With the bank, critical recall held on `test/fresh` (hybrid
  TF-IDF 96.1% before and after, false criticals 4.7% → 3.8%); on `test/claude` TF-IDF lost
  4.5 points (86.8% → 82.3%) and the hybrid 1.4 (94.8% → 93.4%).


### 2.9 Negation veto, learned status and Turkish morphology (2026-12-15)

**Why.** After 2.8, fine-tuned BERTurk alone read negation best (4.3% negated → critical) but
caught only 89% of criticals; the protocol and rules restore recall and bring negated criticals
back. The aim: keep the layers' recall and let BERTurk's reading of negation count.

**New blind sets** (written before any of the tuning below, scored once at the end):
- `test/negation_v2` (348 texts, 116 contrast groups): same spec and anchors as `test/negation`,
  new slots (speaker, tone and spelling combined differently), written by a fresh Claude
  Sonnet agent and Claude Haiku, which had not written test data before. All negated and
  resolved texts are labeled routine (for falls and bleeding the writers added a small other
  need).
- `test/fresh_v2` (420 texts, 140 slots × calm/neutral/urgent): the recipe of `test/fresh`,
  same two writers, and a spec without the topic example sentences, so the test wording cannot
  echo the examples the training generator was given.

`test/negation` (the first blind set) is now a development set: its errors guide the changes.
Caveat: all test sets are written by language models from one spec, so a new blind set may
resemble the old one more than real ward messages would; gains on the dev set may carry over
to the new blind set too easily.

**Tools.**
- *Replay* (`evaluate --dump-probs`, model `replay:<folder>`): BERTurk is trained on Kaggle once
  and its cell probabilities for every dev and test text are saved; the pipeline around it
  (protocol, rules, veto) then runs on a laptop. Replayed runs match direct runs exactly.
- *Negation veto* (`evaluate --veto BELOW`, `triage/pipeline.py`): a critical from any layer
  drops to soon (never lower; the card is flagged for the nurse and never interrupts) when the
  classifier inside the hybrid puts all critical cells together below BELOW.
- *Learned status* (`--status tfidf`): a TF-IDF classifier trained on the affirmed / negated /
  resolved labels of `train/gemini_negation` must also read the problem as absent or over. No
  word list: earlier word-list cues were dropped as too narrow. Falls and bleeding are lowered
  only when the status reads "did not happen", never "is over"; self-harm is never lowered.
- *Morphology* (`triage/morph.py`, model `morph:<spec>`): Zemberek (zemberek-python) normalizes
  informal typing ("daralmiyo" → "daralmıyor") and analyzes every word; the analysis goes into
  the model input next to the text, so the model learns from words and grammar together.
  Zemberek tells negation (daral-ma: `neg`) from inability (al-ama: `unable`), which word lists
  could not. Cached for all 10,222 bank texts (0.2% of words unanalyzed).

**Development results** (dev sets only: the training dev split, `test/claude`, `test/tone`,
`test/fresh`, `test/negation`; BERTurk uncased with tone and negation banks, hybrid + rules):

| Veto | fresh crit. recall | calm criticals | negated → crit. | resolved → crit. |
|---|---|---|---|---|
| none | 95.1% | 96.4% | 10.3% | 16.7% |
| below 0.3, no status | 91.2% | 82.1% | 7.8% | 6.5% |
| below 0.3, learned status | 95.1% | 96.4% | 6.0% | 6.5% |

- Without the status model the veto costs recall, most on calm criticals; with it, no dev set
  lost a critical.
- BERTurk 128k as the base was worse (negated 11.2%).
- What remains are texts BERTurk itself is confident are critical ("cevap veriyo, uyanık"), which
  no veto can fix.
- Morphology with TF-IDF gave no negation gain (alone: 24.1% → 25.9% negated → critical): a bag
  of character pieces cannot tie a `neg` tag to its verb. BERTurk with morphology: next point.

- Morphology inside BERTurk did not lower negated criticals either (uncased alone 4.3% → 6.0%;
  with veto 6.0% → 6.9%), but made BERTurk 128k catch more criticals (training dev split 95.2%,
  `test/claude` 94.8%). What remains are texts that state the opposite of the alarm ("cevap
  veriyor, uyanık") rather than negate it: there is no `neg` to see.
- Averaging two BERTurk models (uncased + 128k with morphology) gave the best recall and the
  fewest false criticals, with negated criticals at 7.8%.

**Stopping point.** The remaining errors are rare wordings, and some are ambiguous on the ward
("uyandı" can itself be urgent for a patient in a coma); tuning further on them would trade
the common case for edge cases. Settings were frozen on 2026-12-15, before any blind scoring.

**Frozen settings** (both reported; neither chosen after seeing blind scores). Both use the
tone and negation banks, negation-aware rules and protocol, and a status model `tfidf`
(threshold 0.5):

| | Classifier inside `hybrid-critical` | Veto below |
|---|---|---|
| A | BERTurk uncased | 0.3 |
| B | average of BERTurk uncased and BERTurk 128k with morphology | 0.5 |

One Kaggle job trains both models once and saves their probabilities; A and B are then scored
once by replay on `test/fresh_v2` and `test/negation_v2`.

**Blind results** (scored once; records `experiments/20261215-194507_*` (A) and
`20261215-194518_*` (B); the models were trained once more for this run, and their dev numbers
matched the development runs):

| | `fresh_v2` crit. recall | false crit. | false interrupts | `negation_v2` affirmed recall | negated → crit. | resolved → crit. | inversions |
|---|---|---|---|---|---|---|---|
| A | 90.2% | 3.1% | 1.3% | 95.3% | 6.9% | 6.0% | 0.0% / 0.9% |
| B | 90.2% | 3.1% | 0.9% | 95.3% | 6.9% | 5.2% | 0.0% / 0.9% |
| Done-when | ≥95% | ≤5% | 0 | ≥95% | ≤5% | ≤5% | ≤2% |

- **Module 1's Done-when is not met.** Negation came close (6.9% and 5.2-6.0%, from 35-47%
  before any negation work on the first blind set), and inversions and false criticals are
  within the limits; critical recall on the new general set is not.
- **The old fresh number was optimistic** (corrected in 2.10: the drop is within chance). The same engines scored 95.1% on `test/fresh` and
  90.2% on `test/fresh_v2` (102 criticals each set: 97 vs 92 caught). `test/fresh` had guided 13+
  variants; the new set guided none, and its spec left out the topic examples (whether the
  first writer saw them is not recorded). Calm criticals: 88.2% (dev: 96.4%).
- **Missed criticals (10 of 102):** four are "vague but alarmed" (unclear/critical → soon, e.g.
  "Babam çok kötü görünüyor"), the slot both writers flagged as a judgment call; two worsening
  breathlessness ("nefes darlığı hızla kötüleşiyor", "oksijen veriliyor ama nefesim daha da
  daralıyor"); a sudden worst-ever headache; bleeding from stitches; fainting that has partly
  passed; sudden disorientation.
- **What the veto cost:** it lowered 2 of the 102 real criticals in `fresh_v2` (one of them
  "BABAM İYİ DEĞİL": "değil" read as negation) and none of the 64 in `negation_v2`. Without
  it recall would be 92.2%, still below the target.
- **A or B:** the same on the blind sets except false interrupts and resolved; A needs one
  model and no Zemberek at runtime.

### 2.10 Checks after an outside review of the paper (2026-12-15)

An AI review of the paper asked for intervals, the veto's trade-off, a ringing share and
same-set comparisons. `python -m triage.stats` replays the frozen engines from the saved
probabilities (no GPU, nothing tuned) and writes `experiments/stats_20261215.json`. Intervals:
bootstrap over slots (a fresh slot's three tones, a negation group's three variants), 10,000 draws.

| Engine | fresh_v2 crit. recall (95% CI) | False crit. | False interr. | neg2 negated → crit. | neg2 resolved → crit. |
|---|---|---|---|---|---|
| A (final) | 90.2% (82.3-96.1) | 3.1% | 1.3% | 6.9% (2.6-12.1) | 6.0% |
| B | 90.2% (82.3-97.1) | 3.1% | 0.9% | 6.9% | 5.2% |
| A, veto off | 92.2% (86.3-97.1) | 3.1% | 1.3% | 9.5% | 18.1% |
| B, veto off | 92.2% (85.3-98.0) | 3.1% | 0.9% | 11.2% | 17.2% |
| TF-IDF hybrid (first engine, demo) | 91.2% (84.3-97.1) | 3.8% | 0.9% | 29.3% | 18.1% |
| TF-IDF hybrid before negation work (rebuilt) | 93.1% (86.3-99.0) | 3.5% | 0.9% | 46.6% | 35.3% |

- **fresh -> fresh_v2 drop is within chance.** A: 95.1% -> 90.2%; slot-bootstrap interval of
  the difference -3.9 to +13.7 points, 17% of draws at or below zero (34 critical slots per set).
  Earlier wording ("the old fresh number was optimistic by five points") overstated it.
- **Criticals that ring (A, fresh_v2):** 67.6% ring, 22.5% top the board silently, 9.8% missed.
  Under-triage 4.0%.
- **Veto trade-off:** -2 of 102 real criticals on fresh_v2, no change in false criticals there;
  on negation_v2 it spares 3/116 negated and 14/116 resolved from critical. Recommendation:
  veto off by default (it already is in code and demo); a pilot's log of the nurse's "really
  critical?" answers would show whether negated requests cause enough false criticals to turn it on.
- **Negated -> critical in the 64 groups with a critical affirmed request:** A 12.5% (8/64),
  without veto 17.2%; first engine before negation work 70.3%.
- **Table V denominators:** in `test/negation` 8 resolved texts are labelled critical by design
  (falls, bleeding, self-harm), so resolved rates are over 108. In `negation_v2` all negated and
  resolved texts are non-critical.
- **Competitors and the ensemble on fresh_v2** (Kaggle, 2026-12-16; raw answers in
  data/generated/compare_fresh2, scored by `python -m compare.report data/generated/compare_fresh2
  --with-tone-bank --model hybrid-critical:tfidf`; ensemble record `20261215-233115_*`):
  Llama 3.1 8B zero-shot 59.8% recall (calm 41.2%, neutral 55.9%, urgent 82.4%), 5.7% false crit,
  urgency acc 70.7%. Dousery: 344 ACİL / 57 NORMAL / 8 ÇOK ACİL / 11 no level; ACİL = critical
  100% / 78.6% false crit; ACİL = soon 5.9% / 0.6%; "112" in 255 of 420 answers. Hybrid ensemble
  (tone + negbank): 91.2% recall, 3.1% false crit, 0.9% false interrupts; negation_v2 affirmed
  96.9%, negated 17.2%, resolved 17.2%. (compare.report's own TF-IDF hybrid, trained on the full
  bank without the negation bank: 92.2% / 3.1%.)
- **Not done (needs people):** few-shot or stronger LLM baseline, nurse + second labeler with kappa.

### 2.11 Final engine: setting A as frozen, veto on (user decision 2026-12-16)

A and B were frozen with the veto on before blind scoring. Switching the veto off after seeing
the blind scores would be choosing on the test set, so the final engine stays **A with the
veto**; the veto is reported as a separable module with its trade-off (2 of 102 real criticals
lost; 3 negated and 14 resolved false criticals spared). For the record, A without the veto
(`python -m triage.stats`, `experiments/stats_20261216.json`):

- **fresh_v2:** recall 92.2% (94/102; slot-bootstrap 86.3-97.1%, Wilson 85.3-96.0%), false crit
  3.1%, false interrupts 1.3%, under-triage 3.6%. Criticals: 67.6% ring, 24.5% silent on top,
  7.8% missed. fresh (first set): 95.1% / 3.5%. Drop fresh -> fresh_v2: -4.9 to +10.8 points
  (27% of draws at or below zero).
- **negation_v2:** affirmed recall 95.3%; negated 9.5% (4.3-15.5); resolved 18.1% (11.2-25.0);
  in the 64 critical groups 17.2% (11/64); inversions 0% negated, 1.7% resolved. Of the 21
  resolved -> critical, 10 are falls, vomited blood and "wanting to die" (critical by engine
  design, labelled routine by these writers); most others are past fainting, unresponsiveness or
  swelling the rules did not read as over.
- **Missed criticals (8):** three vague-but-alarmed (unclear/critical), breathlessness worsening
  under oxygen, bleeding stitches, sudden worst-ever headache, a faint partly recovered from,
  sudden disorientation.
- **A as frozen (with veto), fresh_v2:** recall 90.2% (82.3-96.1), under-triage 4.0%; 67.6% of
  criticals ring, 22.5% silent on top, 9.8% missed; drop from fresh -3.9 to +13.7 points (17% of
  draws at or below zero); negation_v2 inversions 0% negated, 0.9% resolved; 8/64 negated in
  critical groups. Ten misses: the eight above plus "Annemin nefes darlığı hızla kötüleşiyor" and
  "BABAM İYİ DEĞİL, HİÇ İYİ GÖRÜNMÜYOR, HEMEN GELİN!!" (the veto read "değil" as negation).
- **Ring cutoff (dev only, final engine with veto; `Settings.interrupt_above`, frozen at 0.9):** a
  critical rings when the classifier says critical and a rule agrees or confidence >= cutoff.
  Without the veto the table is the same except 5.4% / 5.2% false interrupts at 0.5 / 0.6.

| Cutoff | Criticals ringing | Silent on top | False interrupts |
|---|---|---|---|
| 0.5 | 90.4% | 2.9% | 5.3% |
| 0.6 | 88.2% | 5.1% | 5.1% |
| 0.7 | 84.9% | 8.5% | 2.7% |
| 0.8 | 80.9% | 12.5% | 2.1% |
| **0.9** | **72.8%** | **20.6%** | **2.0%** |
| 0.95 | 62.5% | 30.9% | 2.0% |

  0.8 rings 8 points more criticals for one more false interrupt in 848; to be set on dev
  before the next (bigger) blind set, not changed for the scored results.
- **Next, no urgency:** a bigger blind set (100+ critical slots), nurse validation.

### 2.12 Stronger but light opponents: few-shot 8B models (2026-12-16)

An outside review called zero-shot Llama an easy opponent. The smallest common size of open
instruction-tuned models (8B, 4-bit GGUF, temperature 0, Kaggle T4); for scale, our final engine's
BERTurk uncased has 110.6M parameters (8.03B / 110.6M = 73x) and the first engine's TF-IDF
logistic regression 0.68M weights (28 cells x 24,413 features): Llama 3.1 8B few-shot, and ytu-ce-cosmos
Turkish-Llama-8b-Instruct-v0.1 (Llama 3 8B further trained on Turkish; Q4_K_M from its authors)
zero-shot and few-shot. Few-shot = the zero-shot prompt plus 38 worked examples as earlier chat
turns (`compare/fewshot.json`, `python -m compare.prompts`): training-bank texts only, by a rule
fixed before any run (one per cell, 4 calm criticals, 3 negated + 3 resolved from critical
groups). Run after every engine of ours was frozen, on fresh, fresh_v2 and negation_v2 (1,188 texts
each; 17-27 min per engine). `python -m compare.report data/generated/compare_opponents`,
intervals `python -m compare.opponent_stats ...` (`experiments/opponents_20261216.json`).

| Engine | fresh recall | fresh false crit | fresh_v2 recall | fresh_v2 false crit | neg2 affirmed | neg2 negated | neg2 resolved |
|---|---|---|---|---|---|---|---|
| Final engine (A) | 95.1% | 3.1% | 90.2% (82.3-96.1) | 3.1% (1.3-5.7) | 95.3% | 6.9% | 6.0% |
| Llama 3.1 8B few-shot | 90.2% (83.3-96.1) | 12.3% | 89.2% (82.3-95.1) | 13.5% (10.1-17.3) | 82.8% | 6.0% | 0.9% |
| Cosmos 8B zero-shot | 36.3% | 1.3% | 33.3% | 2.2% | 39.1% | 3.4% | 0.0% |
| Cosmos 8B few-shot | 89.2% | 12.6% | 85.3% (77.5-92.2) | 13.8% (10.4-17.6) | 81.2% | 6.0% | 1.7% |

- Examples close most of the recall gap and most of the calm bias (fresh calm criticals: Llama
  85.3%, Cosmos 88.2%; fresh_v2 calm 79.4% / 73.5% against ours 85.3% for the TF-IDF hybrid).
- False criticals are 4x ours, intervals not overlapping: about one wrong emergency in seven or
  eight on the board.
- Negation: as good or better than our final engine on negated/resolved, but 81-83% of affirmed
  criticals caught in the same groups against 95.3%.
- Turkish training alone did not help: Cosmos zero-shot is more cautious than Llama zero-shot.
- Cell accuracy on fresh: Llama few-shot 73.8%, Cosmos few-shot 69.3%, Cosmos zero-shot 53.1%
  (ours 87.1%). Speed: ~1 s/text on a T4 GPU; our first engine ~2 ms/text in batches on a laptop CPU (one at a time: 2.15).
- Paired slot bootstrap, final engine (A) minus opponent (`experiments/opponents_paired_20261216.json`):
  Llama few-shot recall +4.9 (-2.9 to +12.8) on fresh, +1.0 (-7.8 to +9.8) on fresh_v2; false crit
  -9.1 (-12.6 to -5.7) and -10.4 (-13.8 to -7.2). Cosmos few-shot recall +5.9 / +4.9 (both within
  chance), false crit -9.4 / -10.7 (both clear).
- Infrastructure: the 2026-12-15 Llama run on fresh_v2 had silently run on CPU (122 min instead of
  5; Kaggle's Python 3.13 has no cu124 wheel). Answers are valid (temperature 0); the job now uses
  the cu125 wheel and stops if llama-cpp has no GPU offload.

### 2.13 Third blind general set, three times the critical slots (2026-12-16)

`test/fresh_v3`: 208 slots (102 critical: each of the 17 critical topics 3 times per writer; 106
non-critical: each topic once per writer) x calm/neutral/urgent = 624 texts (306 critical). Spec =
fresh_v2's (heading fixed; "a repeated topic is a different person in a different situation").
Written by four fresh agents (Sonnet a/b, Haiku a/b, 52 slots each) that read only the spec and
their slots. Checks: labels match slots, no duplicates, no Turkish letters in ascii texts (one
"ördek" fixed by hand); 5 short texts are identical to older ones ("annem nefes alamiyo"), kept.
Committed (ba5308e) before any scoring.

**Frozen weights, not retrained:** `python -m triage.kaggle_frozen --banks test/fresh_v3` loads
the weights saved by the Kaggle notebook ai-nurse-triage-final (the source of every replay file)
and recomputes fresh_v2 as a check: max |p - saved p| 9.6e-4 (uncased) and 0 (128k), same top
cell on every text.

**Scored once** (`python -m triage.stats`; opponents `python -m compare.opponent_stats
data/generated/compare_fresh3 --name opponents_fresh3`):

| Engine | Recall (slot 95% CI) | False crit | False interr | Under-triage | Ring / silent / missed |
|---|---|---|---|---|---|
| **A (final)** | **88.2% (83.0-92.8)** | 2.8% | 0.6% | 7.0% | 70.6 / 17.6 / 11.8% |
| A, veto off | 88.6% (83.3-93.1) | 2.8% | 0.6% | 6.9% | |
| B | 88.6% (83.7-93.1) | 3.5% | 0.6% | 7.0% | |
| B, veto off | 88.9% (84.0-93.1) | 3.5% | 0.6% | 6.9% | |
| First engine (TF-IDF hybrid) | 90.5% (86.3-94.4) | 4.1% | 0.3% | 7.2% | 67.3 / 23.2 / 9.5% |
| Before negation work | 90.8% (86.6-94.8) | 5.0% | 0.3% | 6.7% | |
| Llama 3.1 8B zero-shot | 45.8% (39.2-52.3) | 3.1% | | | |
| Llama 3.1 8B few-shot | 81.7% (76.1-86.9) | 11.9% | | | |
| Cosmos 8B few-shot | 78.8% (73.9-83.7) | 14.1% | | | |
| Dousery ACİL = crit / = soon | 100% / 5.2% | 84.3% / 1.9% | | | |

- **Paired, A minus opponent:** Llama few-shot recall +6.5 (0.0 to +13.1), false crit -9.1
  (-12.6 to -6.0); Cosmos few-shot +9.5 (+3.3 to +15.7), -11.3 (-15.1 to -7.5); Llama zero-shot
  +42.5 (+35.3 to +49.7), -0.3 (within chance).
- **Where A misses (36):** unclear/critical 4/18 caught (vague but alarmed -> unclear/soon;
  without that cell 92.4%); neuro/critical 58/72 (sudden confusion -> neuro/soon; recovered
  faint); breathing 68/72, fall/bleeding 52/54, pain 35/36, medication 17/18, emotional and
  other_symptom 18/18. Calm 84.3%, neutral 90.2%, urgent 90.2%; Haiku texts 85.0%, Sonnet 91.5%.
- **Calm criticals:** few-shot Llama 68.6%, Cosmos 65.7%, zero-shot Llama 29.4%.
- Dousery: 552 ACİL, 22 ÇOK ACİL, 43 NORMAL of 624; "112" in 442 answers. Cell accuracy:
  ours 86.9% (compare.report's TF-IDF), Llama few-shot 68.6%, Cosmos few-shot 63.6%, zero-shot 49.8%.
- Opponent run: 12.5-20.4 min per engine on the T4s (GPU check passed).
- **Reading:** across three blind sets the final engine is at 88-90% recall, below the 95% target,
  with the misses concentrated on two judgment-call lines of the grid (vague-but-alarmed, sudden
  confusion); with the larger set our recall advantage over the few-shot 8B models is now
  measurable, and the false-critical advantage holds on every set.

### 2.14 Training pairs for the two hard cells, scored after the fact (2026-12-16)

**Not blind.** The errors of these sets were studied (2.13) before this data was written. The
final engine stays A as frozen; this shows where a fix acts, and needs a new blind set to be claimed.

Cause (2.13): outside unclear/critical and neuro/critical, A caught 96.4% (dev), 94.4% (fresh_v2)
and 96.3% (fresh_v3) of criticals. The training data had 6 texts of sudden confusion.

Data: `data/wardgen/gemini_boundary.py` (Gemini 3.5 Flash Lite, prompt from the grid's cell
definitions only, no test text). Each pair is one writer, tone and spelling, written once on each
side: new vs sudden confusion, vague distress vs vague alarm. Prompt v2: urgent soon messages also
ask for someone now; v1's urgent pairs made "hemen" a critical-only word (1 soon / 51 critical) and
were rewritten. `train/gemini_boundary` 320 texts, `dev/gemini_boundary` 80 texts.
Training: `--with-boundary-bank`; BERTurk retrained on Kaggle (`ai-nurse-triage-boundary`), replay in
`probs/<model>+boundary`, the frozen replay untouched.

Development (A vs A + boundary): dev recall 254/272 → 258/272, false criticals 57/848 → 59/848,
dev neuro 55/64 → 61/64, tone calm criticals 27/28 → 26/28, negated/resolved dev → critical 3/10 →
2/10 of 127; boundary dev criticals 34/40 caught (soon → critical 6/40).

Old sets, scored afterwards (`experiments/boundary_posthoc_20261216.txt`):

| Engine | fresh recall | fresh_v2 recall | fresh_v3 recall | v3 false crit. | neg_v2 negated / resolved |
|---|---:|---:|---:|---:|---:|
| A (frozen) | 95.1% | 90.2% | 88.2% | 2.8% | 6.9% / 6.0% |
| A + boundary | 98.0% | 92.2% | 90.5% | 3.5% | 6.9% / 5.2% |
| First engine | 96.1% | 91.2% | 90.5% | 4.1% | 29.3% / 18.1% |
| First engine + boundary | 98.0% | 93.1% | 91.5% | 4.1% | 28.4% / 18.1% |

fresh_v3 cells, A → A + boundary: neuro 58/72 → 64/72, unclear 4/18 → 6/18, calm criticals 86/102
→ 87/102; fresh_v2: neuro 22/24 → 24/24, unclear 2/6 → 3/6.

Reading: the gain is in sudden confusion; vague alarm barely moves, because that line is a
labeling judgement the writers did not share. Cost about 0.7 points of false criticals, none in
negation. Other critical cells stay at about 96%.

### 2.15 After-the-fact checks asked for by two reviews of the paper (2026-12-20)

**Not blind, nothing tuned, final engine unchanged.** Records: `experiments/posthoc_20261220.json`
(`python -m triage.posthoc`), `experiments/latency_20261220.json` (`triage/latency.py`).

**Lower cutoff** (a request is also critical when BERTurk gives all critical cells together >= cut;
recall / false criticals):

| Cut | dev | fresh_v2 | fresh_v3 | neg_v2 negated |
|---|---:|---:|---:|---:|
| as frozen | 93.4 / 6.7% | 90.2 / 3.1% | 88.2 / 2.8% | 6.9% |
| 0.3 | 95.2 / 7.2% | 93.1 / 4.1% | 90.2 / 3.5% | 8.6% |
| 0.2 | 97.4 / 8.4% | 95.1 / 5.3% | 91.2 / 4.7% | 11.2% |
| 0.1 | 98.5 / 10.4% | 96.1 / 7.5% | 95.1 / 9.4% | 12.9% |

**Layers, veto off** (recall / false criticals, fresh_v2 then fresh_v3):

| Layers | BERTurk | TF-IDF |
|---|---:|---:|
| classifier alone | 77.5 / 1.6%, 71.9 / 1.6% | 77.5 / 1.9%, 76.1 / 2.2% |
| + rules | 82.4 / 2.5%, 79.7 / 1.6% | 79.4 / 2.8%, 82.0 / 2.5% |
| + protocol | 92.2 / 2.8%, 88.6 / 2.8% | 91.2 / 3.5%, 90.5 / 3.8% |
| + both | 92.2 / 3.1%, 88.6 / 2.8% | 91.2 / 3.8%, 90.5 / 4.1% |

- The protocol carries the recall. The 51 rules add none on top of it on the blind sets; they decide
  sound: without them 39.2 / 37.3% of criticals ring instead of 67.6 / 70.6% (false interrupts 0.3 / 0%
  instead of 1.3 / 0.6%).
- **Final minus first engine**, paired slots: recall -1.0, -1.0, -2.3 points (v3: -4.9 to +0.3), false
  criticals -0.6, -0.6, -1.3. Nothing established; the final engine's gain is negation.
- **Speed**, one request at a time, laptop CPU (i7-12650H): first engine 4.9 ms median, final engine
  120 ms (95th percentile 155 ms), with the frozen weights: same cell as the replay on 420/420.
- All language-model answers in every run were valid JSON with a valid urgency.
- **Demo engine**: trained without the negation bank (tone bank only), so it is not exactly the
  first engine of 2.11. A card raised by the protocol used to show a fixed
  "model %60"; since 2026-12-20 the reason line gives the classifier's own answer and confidence
  (decisions identical on 1,184 texts, 70 reason lines changed).
- **Known error, word without context** (first engine, 2026-12-20): the rule "morar" ranks "bacağımı yatağa
  çarptım morardı" (a bruise) breathing/critical, silently on top; "bacağım morardı" even rings. Same cell as
  "annemin dudakları morardı". Not fixed; the paper's Future Work proposes problem + state + a part that
  connects them.
- **Look-alike stress test** (`triage/lookalikes.py`, `experiments/lookalikes_20261220.json`): 32 harmless
  requests sharing words with the rules ("yastığım yere düştü") and 12 emergencies, written after reading
  the rules, so a weakness and not an error rate:

  | Engine | harmless → critical | harmless that ring | emergencies → critical |
  |---|---:|---:|---:|
  | First engine | 29/32 | 24/32 | 12/12 |
  | Final engine | 25/32 | 20/32 | 12/12 |
  | Final engine, rules off | 21/32 | 3/32 | 11/12 |
  | BERTurk alone | 9/32 | n/a | 11/12 |

  Our test sets were not written to contain such requests, so 3% false criticals may be too low for a real
  ward. Decision (2026-12-20): no repair; exceptions fitted to these sentences would prove nothing.
- Reference [4] (PMR-Bench) was revised on arXiv on 2026-12-15 (new title, 20,101 pairs); updated.

---

## 3. Voice results

> **Not a claim (2026-12-15).** Every number below comes from synthetic voices. Real ward audio
> (elderly, weak or accented patients, real noise) will be much harder, so the paper and README
> state no voice performance; voice is listed as future work.

Speech to text ran on Kaggle T4s (faster-whisper); the laptop only re-scores the saved
transcripts, so changing the triage engine needs no new speech run. Runs 1 and 2 read
`test/claude` + `test/tone` aloud (614 texts); run 3 reads `test/fresh` (420 texts). Records:
`data/generated/voice_eval/` (gitignored), scored with `python -m voice.report`.

Runs 1 and 2 were scored with the early engine (TF-IDF + rules, typed texts only). Section
3.1 re-scores run 2 with the final engine; **section 3.2 (the fresh set) is the voice result
to quote.**

**Run 1** (large-v3, 3,684 clips = 614 texts x 2 voices x 3 conditions):

| Condition | WER | Crit. recall, text -> voice | Crit. -> routine |
|---|---:|---:|---:|
| clean | 21.6% | 85.4% -> 80.2% | 5.5% |
| ward | 27.5% | 85.4% -> 76.8% | 5.2% |
| hard | 51.2% | 85.4% -> 57.9% | 18.6% |

The "Merve" voice (a noisy home-trained Piper voice) was far worse (clean WER 54%), which shows
how much the result depends on speech quality. On noise, Whisper hallucinates YouTube
endings ("İzlediğiniz için teşekkür ederim"); a filter catches these (`voice/checks.py`).

**Run 2, STT presets** (3,222 clips per preset):

| Preset | Hard WER | Hard crit. recall | Hard crit. -> routine |
|---|---:|---:|---:|
| large-v3 + Syntia decoding | 53.6% | 56.5% | 18.6% |
| **large-v3 + Syntia decoding + ward hint** | **50.7%** | **63.9%** | **13.7%** |
| turbo + Syntia decoding | 54.8% | 58.6% | 21.1% |

The hint (a short ward vocabulary prompt) helps most in the hard condition, and it adds no
false criticals. It is the preset to use for voice (live voice in the demo is skipped: it
would run Whisper on the laptop).

**The "never routine when in doubt" floor** (a doubtful transcript is never ranked below
soon): critical -> routine falls to about 1-2% in every condition, but about a third of
routine requests rise to soon (clean 32.8%, hard 50.3%). That trade-off is for a nurse to
judge, not for us.

### 3.1 The final engine on voice
Run 2 transcripts, preset large-v3 + Syntia + hint (3,222 clips). Each engine runs on the
original text and on the transcript, so text -> voice is what speech to text costs.

| Engine | Clean crit. | Ward crit. | Hard crit. | Hard crit. -> routine | False crit. clean / hard |
|---|---:|---:|---:|---:|---:|
| TF-IDF + rules (early) | 85.3 -> 80.4% | 85.3 -> 75.8% | 85.3 -> 63.9% | 13.7% | 6.3 / 9.6% |
| TF-IDF + rules + tone bank | 87.0 -> 83.2% | 87.0 -> 80.0% | 87.0 -> 69.5% | 12.6% | 8.2 / 14.2% |
| **Hybrid `critical` + tone bank** (demo) | 96.1 -> **91.6%** | 96.1 -> **89.1%** | 96.1 -> **75.8%** | 11.6% | 9.3 / 15.1% |
| ... + checks + floor | 96.1 -> 91.6% | 96.1 -> 89.1% | 96.1 -> 75.4% | **1.4%** | 9.3 / 14.7% |

Reproduce: `python -m voice.report data/generated/voice_eval/stt/transcripts.jsonl --stt
large-v3-syntia-hint --with-tone-bank --model hybrid-critical:tfidf [--checks --floor listen]`.

- The hybrid's gain survives speech to text: about 11 points of critical recall on clean and
  ward speech, 12 on hard. The *drop* caused by speech to text stays about the same (clean
  about 4.5, ward about 7, hard about 20 points), so the engine does not fix bad audio; it
  just starts higher.
- The price is false criticals on noisy speech (hard 9.6% -> 15.1%): garbled transcripts
  trip protocol facts more often.
- Calm criticals by voice: 95.7% clean, 91.5% ward, 72.3% hard (early engine: 76.6 / 72.3 /
  59.6%).
- With the floor, a critical almost never reaches routine (0.7-1.4%), at the same cost as
  before: 29-45% of routine requests rise to soon.
- **Caveat:** the protocol's first draft was written after seeing `test/claude` errors (2.4),
  and these clips are `test/claude` texts. The *absolute* voice numbers are therefore
  optimistic; the text -> voice drop is the more trustworthy figure. Section 3.2 is the clean
  check.

### 3.2 Voice on the fresh set (the number to quote)
Run 3: `test/fresh` read aloud by the same test voices, same three conditions, preset
large-v3 + Syntia + hint: 2,520 clips (420 texts x 2 voices x 3 conditions), 4 workers on
2 T4s, about 18 minutes (`data/generated/voice_eval/fresh/`). Nothing was tuned on it.

| Engine | Clean crit. | Ward crit. | Hard crit. | Hard crit. -> routine | False crit. clean / ward / hard |
|---|---:|---:|---:|---:|---:|
| TF-IDF + rules (early) | 88.2 -> 87.7% | 88.2 -> 85.3% | 88.2 -> 68.1% | 16.7% | 4.9 / 4.7 / 8.2% |
| **Hybrid `critical` + tone bank** | 96.1 -> **95.1%** | 96.1 -> **94.6%** | 96.1 -> **80.4%** | 11.8% | 6.0 / 5.8 / 10.1% |
| ... + checks + floor | 96.1 -> 95.1% | 96.1 -> 94.6% | 96.1 -> 79.9% | **0.0%** | 6.0 / 5.8 / 9.6% |

WER: clean 16.2%, ward 21.3%, hard 46.4%. Reproduce: `python -m voice.report
data/generated/voice_eval/fresh/transcripts.jsonl --with-tone-bank --model
hybrid-critical:tfidf [--checks --floor listen]`.

- **The hybrid's lead holds by voice and is not an artefact of the biased set:** 7-12
  points over the early engine in every condition.
- Speech to text costs little in clean and ward speech (1-1.5 points) and a lot in hard
  audio (about 16 points). The fresh texts are easier to hear than `test/claude` (clean WER
  16% vs 20%), so this drop is smaller than in 3.1.
- **Not a finding: "urgent requests are the hardest to hear".** The overall numbers above
  are sound, but split by tone they are confounded. Each text is read by one Drifting voice
  plus one other voice chosen by `id % 3`, and the fresh set's ids cycle calm / neutral /
  urgent, so every urgent text got piper-merve (the worst voice) and every calm text got
  piper-dfki (the best). With the Drifting voices alone, which read every tone: clean WER
  calm 5.9%, neutral 16.7%, urgent 14.6%, and hard-condition critical recall calm 82.4%,
  neutral 70.6%, urgent 73.5% (34 criticals each, about 3 points per text). Calm texts are
  heard more easily, probably because they are written in tidier Turkish; urgent ones are no
  worse than neutral. The voice choice now rotates (`voice/run_eval.py`, `_rotate`), so later
  runs give every tone every voice.
- With the floor, **no** critical reached routine in any condition; 20-42% of routine requests
  rose to soon.
- **The worst error is a dropped negation**, and no check catches it:
  "babam nefes alamıyor" was heard as "babam nefes alıyor" ("is breathing") with high
  confidence, so it was ranked soon and not flagged for listening. A typed request cannot fail
  this way. This is the main argument for attaching the recording to every voice card.

---

## 4. Negative results (kept on purpose)

- **Frozen embeddings did not beat TF-IDF** (2.2), not even the Turkish-specific model, on
  their own. In an ensemble with TF-IDF they help (2.6).
- **Fine-tuned BERTurk did not catch more criticals than TF-IDF** (2.6), alone or in the hybrid.
- **Hybrid `protocol` mode** (the protocol decides whenever it can): dev critical recall falls
  to 82.0%. The protocol is a good *net*, not a good *judge*.
- **Hybrid `both` mode** was rejected (2.1).
- **Training on transcripts** barely helped. It cut hard-condition critical -> routine from
  18.6% to 14.3% and did little else.
- **STT confidence alone** flags few of the confident mishearings. Adding triage uncertainty
  catches more, but then 35-60% of clips get a "listen" flag, which is too often to be useful.
- **The tone bank** raised false criticals on `test/claude` (5.7% -> 8.5%) while it fixed
  the tone shortcut.

---

## 5. The demo (`backend/`, `frontend/`)

A replayed ward shift (`uv run uvicorn backend.app:app --port 8000`, then `/board` and
`/patient`). The engine is hybrid `critical` + TF-IDF trained on `train/gemini` +
`train/gemini_tone`. The board orders by urgency, then waiting time. Each card shows its
reasons in Turkish ("kural: ...", "model %91", "protokol: kusma + koyu kusmuk"). A critical
based only on a weak model guess is shown as "Olası kritik" rather than "Kritik", and only
confident criticals beep. When completing a critical, the nurse says whether it really was
critical. That answer goes to an append-only event log, which is how false alarms would be
measured in real use.

---

## 6. Caveats (must be in the report)

1. **Home ground.** The grid, the label definitions and all data are ours. The competitors
   were not built for our grid. Llama got the grid definitions in its prompt; Dousery was used as
   published, with its own levels mapped onto ours. A fairer comparison needs a dataset
   neither side wrote.
2. **Synthetic text only.** No real patient wrote any of it. Fresh-set texts are by a
   different model from the training texts, but language models share habits.
3. **No clinical validation.** No nurse has checked the labels, the grid or the protocol yet.
   The plan is to ask a nursing student to label about 100 texts as a gold standard.
4. **Voice is TTS, not people.** Real patients (weak, elderly, accented, in pain) will be
   harder to hear than these voices. Quote the fresh-set voice numbers (3.2), not 3.1.
5. **Small subsets.** Each fresh-set tone has 34 criticals, so one text is about 3 points.
6. **The protocol was partly written after seeing test errors**; that is why the fresh set
   exists (2.4). Its `test/claude` numbers should not be quoted as unbiased.
7. **Negation is reduced, not solved** (2.8): on the blind negation set the best engine with
   full recall (hybrid BERTurk uncased) still ranks 10.3% of negated requests critical. The
   negation set has now been scored once per configuration; further fixes need a new blind set.
8. **The negation dev set and training bank share a writer (Gemini)**, which made dev results
   optimistic (2.8).

---

## 7. Related work

- **Enlitic** (radiology worklist triage): sorts imaging studies so the urgent ones are read
  first, and never gives the diagnosis. It is a precedent for the "sort, never decide" design.
- **PMR-Bench** (Gatto et al., arXiv:2601.13178, 2026): a public English benchmark for triage of asynchronous patient
  portal messages, framed as pairwise ranking ("which of the two is more urgent"), with 1,569
  unique messages. It is the closest in task, but English, outpatient and asynchronous.
- **Few-shot LLM triage of online patient inquiries** (Zhou and Li, arXiv 2605.15680, 2026):
  real English inquiries in four action classes; TF-IDF and BioBERT baselines vs six prompted
  LLMs at 0, 4 and 12 shots. Best macro-F1 Claude Haiku 4.5, 12-shot (0.475; BioBERT 0.378);
  best urgent-or-higher recall GPT-4o-mini, 12-shot (0.984). It shows what prompting can reach
  with examples; our Llama comparison is zero-shot.
- **TR-MTEB** (Baysan and Güngör, Findings of EMNLP 2025): the Turkish embedding benchmark we
  used to pick embedding models.
- **Tzeng 2010**: the ranking of ward call-light request types used to weight topics.
- Full literature review, 2026-12-14: `docs/literature.md` (about 80 works; patient-message,
  ED and Turkish triage, nurse calls, negation and test methods).
- No public dataset of **real** Turkish patient requests with urgency labels was found. A Kaggle
  set by Dousery's author has Turkish emergency complaints with urgency 1-5 and model-written
  responses ("realistic", not stated whether real), without request categories or non-clinical
  needs. That is why we built our own
  (professor approved: own synthetic data is fine, but beating a published dataset's results
  would otherwise be required).

---

## 8. Next

- Nurse-student labels for about 100 texts (gold standard; also checks the grid).
- Negation (2.8): make the protocol's facts as negation-aware as BERTurk, then score on a
  **new** blind negation set (the current one has been used).
- Decide the demo engine: hybrid BERTurk uncased is the best negation/recall balance, but needs
  torch and BERTurk on the laptop.
- A new blind test set before any more tuning (2.6).
- Decide whether the demo should run the ensemble hybrid (better, but needs torch and about
  2.5 GB of models on the laptop).
