title: Sorting, Not Deciding: A Turkish Triage Engine for Ward Patient Requests
authors: [Author Name]
header: AI IN HEALTHCARE, COURSE PROJECT, 2026
abstract: A ward call button tells the nurse that someone needs them, but not why. We built an engine that reads a short Turkish request, typed or spoken at the bedside, and sorts it into one of 28 cells (category × urgency) so that a nurse board can put emergencies first. The engine never diagnoses, never asks the patient follow-up questions and never decides care: it only orders and flags. It combines a classifier, 51 hand-written safety rules and a readable 47-line protocol. No public Turkish dataset exists for this task, so we generated synthetic data and kept a final test set written blind to our design. On that set (420 texts) the engine catches 96.1% of critical requests with 3.8% false criticals, while Llama 3.1 8B (zero-shot) catches 61.8% and Dousery, a published Turkish medical triage model, calls about 80% of all requests urgent. An ensemble of TF-IDF and two embedding models keeps that recall and cuts false criticals to 2.5%. Read aloud by synthetic voices and transcribed with Whisper, critical recall stays at 95.1% in clean audio and 94.6% with ward noise, and falls to 80.4% in hard audio. A second blind test set of negation pairs shows the main weakness: every engine, including fine-tuned BERTurk, ranks a large share of negated symptoms ("bayılmadı", did not faint) as critical. All labels and data are ours and no nurse has validated them yet.
index_terms: Clinical decision support, negation, nurse call system, synthetic data, text classification, triage, Turkish natural language processing.
---

## Introduction

On a hospital ward, a patient who needs something presses a call button. A light comes on at the nurse station, and a nurse walks to the room to find out what is wrong. The call carries no content: a request for water and a patient who cannot breathe look the same until someone arrives. When several calls come at once, the order in which they are answered depends on who is free and which light they see first.

If the request carried a few words ("nefes alamıyorum", I cannot breathe; "su alabilir miyim", may I have water), the calls could be sorted before anyone walks. This is the task of this work: a **triage engine** that reads a short Turkish request and places it in a grid of categories and urgency levels, so that a nurse board shows emergencies first and gives the nurse a reason for each position.

Two design principles shaped the engine. First, *sort, never decide*: the engine orders and flags; it does not diagnose, does not advise patients and does not replace the nurse's judgement. Second, *never question the patient*: asking follow-up questions is the nurse's job, and an automated dialogue slows a patient down at the worst moment. A third principle governs alarms: *order generously, interrupt carefully*. Interruptions harm nursing work; each interruption during medication administration was associated with about a 12.7% increase in clinical errors [1]. So every likely critical request goes to the top of the board, but only confident ones make a sound.

The main metric is **critical recall**, the share of truly critical requests the engine ranks critical. A missed critical is the worst error; a false critical costs a walk. False criticals still matter, because a board where everything is red sorts nothing.

Our contributions are: (1) a grid of 12 request categories and 28 category-urgency cells for a Turkish internal medicine ward, with labeling rules for hard cases; (2) synthetic Turkish data, including a *tone bank* that breaks the shortcut "panicky wording means critical", a *fresh* test set written blind to our design, and a blind *negation* test set; (3) a hybrid engine of classifier, safety rules and a nurse-readable protocol, where every decision names its reason; (4) a head-to-head comparison with two existing engines on the same texts; (5) a voice evaluation with synthetic speech, ward noise and Whisper; and (6) a working demo with a replayed ward shift.

## Related Work

**Triage of patient messages.** The closest tasks in the literature concern written messages from patients outside the hospital. PMR-Bench [2] frames triage of asynchronous patient portal messages as pairwise ranking (which of two messages is more urgent), with 1,569 unique messages and over 2,000 test pairs, some paired with real health-record data. Zhou and Li [3] sorted real English online health inquiries into four action classes and compared TF-IDF and BioBERT baselines with six prompted language models at 0, 4 and 12 shots. Claude Haiku 4.5 with 12 shots had the best macro-F1 (0.475, against 0.378 for BioBERT), GPT-4o-mini with 12 shots the best urgent-or-higher recall (0.984), and the urgent class stayed the hardest for every model. Both works are in English and concern messages that can wait hours, not a ward where a request may need an answer within minutes.

**Sorting without deciding.** Commercial radiology triage reorders the radiologist's worklist so that likely urgent studies are read first, without reporting the finding itself. Our engine follows the same pattern for ward requests: it changes the order, not the decision.

**Ward requests.** Tzeng [4] surveyed 808 nursing staff on the reasons patients use call lights; bathroom help, pain medication and IV or pump problems lead the list. We used this ranking to weight topics in our synthetic data.

**Turkish language resources.** We chose embedding models from the Turkish text-embedding benchmark TR-MTEB [5], and we fine-tuned BERTurk [6]. We found no public Turkish dataset of patient requests with urgency labels. Dousery [7] is a published Turkish medical triage model and one of our two competitors; Llama 3.1 8B Instruct [8] is the other.

## Methods

### The Request Grid

A request is labeled with one *cell*: a category and an urgency level (critical, soon or routine). The 12 categories are breathing, pain, neuro (consciousness), other symptom, fall or injury, physical help, comfort and supplies, medication, equipment, information, emotional, and unclear. Not every category has every urgency (a request for supplies is never critical), which gives 28 cells. Each cell has a one-line meaning, for example *breathing/critical: cannot breathe, or breathlessness getting rapidly worse*, and example topics.

Hard-case rules keep labels consistent: label the current state, not the topic (pain that has passed is routine); vague distress with no stated need is at least *soon*; with several needs, the most urgent decides; a relative speaking for the patient is labeled like the patient; a routine toilet request from a patient who cannot walk alone becomes *soon*. The grid was written by the author and has not been validated by a nurse.

### Data

All texts are synthetic, generated by large language models from a slot specification: a cell, a topic, a speaker (patient or companion), a register, a spelling style (with and without Turkish letters, typos, chat spelling such as "alamiyom") and a patient context. Table I lists the sets. Training and test texts come from different model families, so a classifier cannot score well by learning one generator's style.

Table: Text Sets
| Set | Texts | Written by | Use |
|---|---:|---|---|
| Training | 5,600 | Gemini | train; 20% held out as dev |
| Tone bank | 956 | Gemini | train only |
| Claude test | 560 | Claude | test |
| Tone test | 54 | Claude | tone shortcut |
| Fresh test | 420 | Claude, blind | final test |
| Negation test | 348 | Claude Opus + Sonnet, blind | negation |

Three sets exist because of problems found along the way. The first model learned that panicky wording means critical: a calm "annemin dudakları morardı" (my mother's lips turned blue) was easy to miss, while an excited "ACİL battaniye lazım!" (URGENT, I need a blanket!) was flagged critical. The *tone bank* adds calm emergencies and panicky trivia, so tone and urgency are no longer correlated. The protocol (Section III-C) was first drafted after we had seen which Claude-test criticals every model missed, which made its score there optimistic. A separate model instance, which never saw our rules, protocol, errors or test texts, therefore wrote the *fresh* set: one calm, one neutral and one urgent text per slot. Finally, the *negation* set contains 116 contrast groups over 29 symptom topics. Each group has the same request three ways: affirmed (the problem is happening), negated (it is not) and resolved (it is over). Two different Claude models each wrote half from the grid and a slot list alone.

### The Engine

The engine runs in layers. Text is first folded (lower case, Turkish letters to ASCII), so "nefes alamıyorum" and "nefes alamiyom" meet. (1) A pressed category button (for example "Ağrı", pain) gives the category directly. (2) A classifier predicts the cell with a confidence. (3) A *protocol*, a readable table of 59 facts (word patterns such as *vomit*, *dark vomit*, *breath*) and 47 ordered lines such as "vomit + (blood or dark vomit) → other_symptom/critical", acts as a safety net: in the chosen *hybrid critical* mode the classifier decides the cell, but a protocol critical line overrides a non-critical answer. (4) 51 safety rules on red-flag phrases ("nefes alamıyorum", "bayıldı", "kan kusuyor") force critical; rules only raise urgency and always win. (5) Patient context applies, such as the toilet rule above. (6) Flags mark *uncertain* cases and decide which criticals *interrupt*: a doubtful critical tops the board but does not ring.

Every decision carries its reasons, shown on the board in Turkish: "kural: nefes alamıyorum" (rule), "model %91", "protokol: kusma + koyu kusmuk" (protocol: vomiting + dark vomit).

We compared classifiers: TF-IDF (character 2-5-grams and word 1-2-grams, logistic regression); frozen sentence embeddings (multilingual-e5 base and large [9], bge-m3 [10] and turkish-embedding-model, chosen from TR-MTEB) with logistic regression; fine-tuned BERTurk (cased, uncased and 128k vocabulary; 4 epochs, learning rate 3·10⁻⁵, settings fixed before any run); and soft-voting ensembles that average cell probabilities. All choices were made on the development set only.

### Competitors

Both competitors ran on a Kaggle GPU on exactly the same texts. Dousery [7], a Llama 3 based Turkish triage model in 4-bit GGUF form, received the raw request with the system prompt from its model card and answers with a level and advice ("ACİL: ..."). Its levels do not match ours, so we mapped them two ways: ACİL as critical and ACİL as soon. Llama 3.1 8B Instruct [8] ran zero-shot with a system prompt that holds what a human labeler gets: every cell's meaning, example topics and the hard-case rules; it answers in JSON. All engines are scored on urgency (critical, soon, routine), the one scale all three produce.

### Voice

No real recordings were available, so test texts were spoken by text-to-speech voices (Drifting TTS speakers, Piper voices and MMS) and degraded three ways: *clean*, *ward* (ward noise and background talk) and *hard* (noise, reverberation and low bandwidth). Each text was read by two voices in all three conditions. faster-whisper (Whisper large-v3 [11], with tuned decoding and a short ward-vocabulary hint) transcribed them, and triage ran on both the original text and the transcript, so the difference is what speech recognition costs.

### Metrics

Critical recall comes first. We also report false criticals (non-critical requests ranked critical), under-triage (any level too low), urgency and cell accuracy, word error rate (WER) for voice, and for the negation set the share of negated or resolved requests ranked critical and *inversions*, where a negated twin is ranked above its affirmed request.

## Results

### Building the Engine

Table II shows the development history. Rules alone catch about half the criticals: people describe emergencies in more ways than a phrase list can hold. The protocol alone is weaker than the classifier, and letting it decide everything hurts (82.0%); used as a net for criticals only, it adds about two points. The "raise" mode ties on recall but changes more cells, so "critical" was chosen. Frozen embeddings tied TF-IDF (94.8% vs 94.1%), but missed different texts: of about 40 missed criticals on the Claude test, only 6 were shared.

Table: Development Set (n = 1,120)
| Step | Crit. recall | False crit. | Cell acc. |
|---|---:|---:|---:|
| Safety rules alone | 55.5% | | |
| TF-IDF + rules | 94.5% | 3.8% | 88.1% |
| + tone bank | 94.1% | 5.5% | 86.7% |
| Protocol alone | 73.9% | 5.5% | 68.5% |
| Hybrid "raise" | 96.0% | 7.4% | 82.3% |
| **Hybrid "critical"** | **96.0%** | 7.4% | **85.6%** |
| Hybrid "protocol" | 82.0% | 5.7% | 74.4% |

### The Tone Shortcut

Without the tone bank, the classifier alone caught only 64.3% of the 28 calm criticals in the tone test, and 26.9% of the 26 panicky non-criticals were flagged critical. With the tone bank, calm criticals rose to 89.3% (100% for the final hybrid) and panicky false criticals fell to 0%. The price was more false criticals on the Claude test (5.7% to 8.5%).

### Head-to-Head Comparison

On the fresh set the hybrid raised critical recall from 89.2% (TF-IDF and rules) to 96.1% for about one point more false criticals, with no false interrupts. The gain held on texts nobody had seen, so the protocol adds real knowledge rather than patches for known errors. Table III compares the engines.

Table: Fresh Test Set, Urgency Scale (n = 420)
| Engine | Crit. recall | False crit. | Urg. acc. | Cell acc. |
|---|---:|---:|---:|---:|
| **Ours (hybrid)** | **96.1%** | 3.8% | **90.5%** | **87.1%** |
| Llama 3.1 8B | 61.8% | 3.1% | 73.1% | 58.3% |
| Dousery, ACİL = crit. | 100% | 74.8% | 42.1% | |
| Dousery, ACİL = soon | 2.9% | 0% | 50.7% | |

Llama 3.1 is cautious but misses many emergencies, most often the calm ones: critical recall 52.9% on calm texts, 58.8% neutral and 73.5% urgent, against 94.1%, 94.1% and 100% for our engine. This is the tone shortcut again, in a model we did not train. Dousery does not sort: it called 337 of 420 requests ACİL, 78 NORMAL and 3 ÇOK ACİL. It also writes diagnoses and tells patients to call 112 (on an earlier 614-text run, a diagnosis in 298 answers and 112 in 393), which breaks the first design principle for a patient-facing device.

### BERTurk and Ensembles

Table IV compares stronger classifiers with the same splits, rules on top in every row. The hybrid over a three-model ensemble (TF-IDF, turkish-embedding-model and bge-m3) is the best engine: it keeps the demo engine's critical recall, nearly halves false criticals and under-triage, and gets six more points of cells right. It was also best on the development set (96.7% vs 96.0%), a margin of about two texts. BERTurk alone gets more cells right than TF-IDF with fewer false criticals but catches no more criticals. The ensemble needs torch and about 2.5 GB of models, so the demo still runs the TF-IDF hybrid.

Table: Classifiers on the Fresh Set (rules on top)
| Classifier | Crit. recall | False crit. | Cell acc. |
|---|---:|---:|---:|
| TF-IDF | 89.2% | 3.5% | 86.4% |
| BERTurk uncased | 88.2% | 1.9% | 91.0% |
| BERTurk 128k | 89.2% | 3.8% | 89.5% |
| Ensemble | 90.2% | 1.3% | 92.9% |
| Hybrid, TF-IDF | 96.1% | 4.7% | 87.1% |
| Hybrid, BERTurk 128k | 95.1% | 5.0% | 90.0% |
| **Hybrid, ensemble** | **96.1%** | **2.5%** | **93.3%** |

### Negation

The fresh set holds about 6 negated or "it is better now" texts in 420, none critical, so the scores above say little about negation. The blind negation set measures it directly (Table V). All engines catch 89-97% of the affirmed criticals, but they also rank a third to almost half of the negated requests critical, and many of these would ring. Turkish marks negation inside the verb ("bayıl-ma-dı", did not faint), and the critical phrase "nefes ala-mı-yor" (cannot breathe) is itself negative, so to n-grams a negation suffix looks like a sign of emergency. BERTurk reads negation better than TF-IDF (34.5% vs 45.7% negated ranked critical) but is far from our limit of 5%. With rules on top, the rules alone flag about 27% of negated texts ("bayıl" inside "bayılmadı"), a floor no classifier can lower. [Section to be completed: negation training data and the final blind score.]

Table: Blind Negation Set (116 groups)
| Engine | Affirmed crit. recall | Negated → crit. | Resolved → crit. |
|---|---:|---:|---:|
| TF-IDF + rules | 95.3% | 45.7% | 30.6% |
| BERTurk uncased + rules | 92.2% | 34.5% | 24.1% |
| Ensemble + rules | 93.8% | 39.7% | 25.9% |
| Hybrid, TF-IDF | 96.9% | 47.4% | 32.4% |
| Hybrid, ensemble | 96.9% | 44.0% | 28.7% |
| TF-IDF alone, no rules | 89.1% | 37.9% | 18.5% |

### Voice

Table VI shows critical recall from text to speech on the fresh set (2,520 clips). WER was 16.2% in clean audio, 21.3% with ward noise and 46.4% in hard audio. Speech recognition costs little in clean and ward audio and about 16 points in hard audio; false criticals rose with noise (6.0%, 5.8%, 10.1%). With a *never routine when in doubt* floor for doubtful transcripts, no critical request was ranked routine in any condition, at the cost of raising 20-42% of routine requests to soon. On noise, Whisper sometimes writes video-subtitle phrases ("İzlediğiniz için teşekkür ederim"); a filter turns these into *unclear/soon*, like the old call button. The most dangerous error is a dropped negation: "babam nefes alamıyor" (my father cannot breathe) was heard as "babam nefes alıyor" (is breathing) with high confidence.

Table: Critical Recall, Text → Speech
| Engine | Clean | Ward | Hard |
|---|---:|---:|---:|
| TF-IDF + rules | 87.7% | 85.3% | 68.1% |
| **Hybrid** | **95.1%** | **94.6%** | **80.4%** |

## Demo

The engine runs in a small web application (FastAPI with plain HTML and JavaScript). A replayed ward shift sends scripted requests at a chosen speed. The nurse board orders cards by urgency, then waiting time; each card shows room, bed, the request, a Turkish reason line and badges such as *Kritik*, *Olası kritik* (a critical from a weak guess only, which tops the board without claiming certainty) and *Refakatçi* (companion). Only confident criticals beep. When completing a critical, the nurse answers whether it really was critical. Every event goes to an append-only log protected from edits; in real use, these answers would measure the false-alarm rate on real requests, which synthetic data cannot.

## Discussion

**What worked.** A plain classifier with a readable safety layer beat both a general 8B language model and a published medical model on this task. The task is narrow and well defined, and a model trained on thousands of examples of exactly this task has an advantage over one prompted to do it. The protocol matters less for its numbers than for its form: a nurse can read "vomit + dark vomit → critical", disagree and change it.

**What tone and negation taught us.** Both our first model and Llama 3.1 treated calm wording as a sign of low urgency, a dangerous bias because seriously ill patients are often quiet, and invisible unless tested. Negation is the same kind of blind spot: it was absent from the training data and almost absent from the test sets, so no score showed it until a dedicated set was written. Each targeted test set we added found a weakness the general sets could not.

**Contamination.** The protocol was first written after seeing test errors. Instead of reporting that score, we wrote a new test set blind to the design and reported only that. We think this is the most important methodological choice in the project, and we followed it again for negation, using a Gemini-written development set for fixes and keeping the Claude-written negation set blind.

**Why not just use a language model?** A larger model with few-shot examples might do much better than our zero-shot baseline [3]. But a ward device that sends patient words to a cloud service raises privacy and availability questions, and Dousery shows a second risk: a medical model's habit of advising and diagnosing is hard to switch off. Our engine runs on an ordinary laptop CPU without network access and cannot say anything it was not written to say.

## Limitations

The grid, labels and data are ours, and the competitors were not built for our grid, so all comparisons are on home ground. No patient wrote any of these texts, and language models share habits. No nurse has checked the grid, the labels or the protocol; a nursing student labeling about 100 texts would be the first step. Synthetic voices are easier to hear than elderly, weak or accented patients. Each tone group in the fresh set has 34 critical texts, so one text moves a percentage by about three points. Thirteen variants have been scored on the fresh set, so it is no longer fully blind. Finally, we did not measure what matters most: whether sorting requests changes response times or outcomes on a real ward.

## Conclusion

A small, explainable engine can sort Turkish ward requests well enough to put 96% of emergencies at the top of a nurse's board, on data written blind to its design, and it does so more safely than the two existing engines we could test. A blind negation test shows where it is weakest: negated symptoms are often ranked critical. Next steps, in order of value, are nurse validation of the grid and about 100 labels, the negation fix and its blind score, a new blind test set before further tuning, and real requests from a real ward.

## Acknowledgment

All training and test texts were generated by large language models (Gemini and Claude), as described in Section III-B. AI coding assistance was used to build the software. [Adjust to the course's disclosure rules.]

## References

1. J. I. Westbrook, A. Woods, M. I. Rob, W. T. M. Dunsmuir, and R. O. Day, "Association of interruptions with an increased risk and severity of medication administration errors," *Archives of Internal Medicine*, vol. 170, no. 8, pp. 683-690, 2010.
2. J. Gatto, P. Seegmiller, T. Burdick, P. Resnik, R. Rahat, S. DeLozier, and S. M. Preum, "Medical triage as pairwise ranking: a benchmark for urgency in patient portal messages," arXiv:2601.13178, 2026.
3. L. Zhou and J. Li, "Few-shot large language models for actionable triage categorization of online patient inquiries," arXiv:2605.15680, 2026.
4. H.-M. Tzeng, "Perspectives of staff nurses of the reasons for and the nature of patient-initiated call lights: an exploratory survey study in four USA hospitals," *BMC Health Services Research*, vol. 10, art. 52, 2010.
5. M. S. Baysan and T. Güngör, "TR-MTEB: a comprehensive benchmark and embedding model suite for Turkish sentence representations," in *Findings of the Association for Computational Linguistics: EMNLP 2025*, Suzhou, China, Nov. 2025, pp. 8867-8887.
6. S. Schweter, "BERTurk: BERT models for Turkish," Zenodo, 2020.
7. Dousery, "turkish-medical-triage-llama3-gguf," Hugging Face model card. [Online]. Available: https://huggingface.co/dousery/turkish-medical-triage-llama3-gguf
8. A. Grattafiori et al., "The Llama 3 herd of models," arXiv:2407.21783, 2024.
9. L. Wang, N. Yang, X. Huang, L. Yang, R. Majumder, and F. Wei, "Multilingual E5 text embeddings: a technical report," arXiv:2402.05672, 2024.
10. J. Chen, S. Xiao, P. Zhang, K. Luo, D. Lian, and Z. Liu, "BGE M3-Embedding: multi-lingual, multi-functionality, multi-granularity text embeddings through self-knowledge distillation," arXiv:2402.03216, 2024.
11. A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey, and I. Sutskever, "Robust speech recognition via large-scale weak supervision," in *Proc. 40th Int. Conf. Machine Learning (ICML)*, 2023, pp. 28492-28518.
