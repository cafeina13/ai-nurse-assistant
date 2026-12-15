title: Sorting, Not Deciding: A Turkish Triage Engine for Ward Patient Requests
authors: [Author Name]
header: AI IN HEALTHCARE, COURSE PROJECT, 2026
abstract: A ward call button tells the nurse that someone needs them, but not why. We built an engine that reads a short Turkish request typed at the bedside and sorts it into one of 28 cells (category × urgency) so that a nurse board can put emergencies first. The engine never diagnoses, never asks the patient follow-up questions and never decides care: it only orders and flags. It combines a classifier, 51 hand-written safety rules and a readable 47-line protocol. We found no public dataset of real Turkish patient requests with urgency labels, so we generated synthetic data and kept test sets written blind to our design. On the first such set (420 texts) the engine, with a TF-IDF classifier, catches 96.1% of critical requests with 3.8% false criticals, while Llama 3.1 8B (zero-shot) catches 61.8% and Dousery, a published Turkish medical triage model, calls about 80% of all requests urgent. A blind set of negation contrast groups exposed the main weakness: every engine ranked 35-47% of negated symptoms ("bayılmadı", did not faint) as critical. Negated training examples, negation-aware safety rules and a veto in which fine-tuned BERTurk, confirmed by a learned status model, may lower such criticals brought this to 6.9% on a second blind negation set. On a second blind general set, written after all tuning, the final engine catches 90.2% of critical requests with 3.1% false criticals, below our 95% target: the first set, after guiding development, had been optimistic by about five points. All labels and data are ours and no nurse has validated them yet.
index_terms: Clinical decision support, negation, nurse call system, synthetic data, text classification, triage, Turkish natural language processing.
---

## Introduction

On a hospital ward, a patient who needs something presses a call button. A light comes on at the nurse station, and a nurse walks to the room to find out what is wrong. The call carries no content: a request for water and a patient who cannot breathe look the same until someone arrives. When several calls come at once, the order in which they are answered depends on who is free and which light they see first.

If the request carried a few words ("nefes alamıyorum", I cannot breathe; "su alabilir miyim", may I have water), the calls could be sorted before anyone walks. This is the task of this work: a **triage engine** that reads a short Turkish request and places it in a grid of categories and urgency levels, so that a nurse board shows emergencies first and gives the nurse a reason for each position.

Two design principles shaped the engine. First, *sort, never decide*: the engine orders and flags; it does not diagnose, does not advise patients and does not replace the nurse's judgement. Second, *never question the patient*: asking follow-up questions is the nurse's job, and an automated dialogue slows a patient down at the worst moment. A third principle governs alarms: *order generously, interrupt carefully*. Interruptions harm nursing work; each interruption during medication administration was associated with about a 12.7% increase in clinical errors [1]. Alarms that ring too often stop being heard: 72-99% of clinical alarms are false, and alarm fatigue has been linked to patient deaths [2]. So every likely critical request goes to the top of the board, but only confident ones make a sound.

The main metric is **critical recall**, the share of truly critical requests the engine ranks critical. A missed critical is the worst error; a false critical costs a walk. False criticals still matter, because a board where everything is red sorts nothing.

Our contributions are: (1) a grid of 12 request categories and 28 category-urgency cells for a Turkish internal medicine ward, with labeling rules for hard cases; (2) synthetic Turkish data, including a *tone bank* that breaks the shortcut "panicky wording means critical", a *fresh* test set written blind to our design, a blind *negation* test set and a negation training bank; (3) a hybrid engine of classifier, safety rules and a nurse-readable protocol, where every decision names its reason; (4) a head-to-head comparison with two existing engines on the same texts; (5) a negation study with blind contrast-group test sets, negated training examples, negation-aware rules and a veto by fine-tuned BERTurk confirmed by a learned status model, with Turkish morphological analysis tested as model input; and (6) a working demo with a replayed ward shift.

## Related Work

**Triage of patient-written messages.** Si et al. [3] classified 1,756 English portal messages into three urgency levels; only about 10% were urgent, so they reported macro-F1 rather than accuracy. PMR-Bench [4] frames portal-message triage as pairwise ranking (which of two messages is more urgent), with 1,569 unique messages and over 2,000 test pairs, some paired with real health-record data. Zhou and Li [5] sorted real English online health inquiries into four action classes and compared TF-IDF and BioBERT baselines with six prompted language models at 0, 4 and 12 shots. Claude Haiku 4.5 with 12 shots had the best macro-F1 (0.475, against 0.378 for BioBERT), GPT-4o-mini with 12 shots the best urgent-or-higher recall (0.984), and the urgent class stayed the hardest for every model. Moura Junior et al. [6] compared six language models on real portal messages; four, one of them small enough to run on site, reached an urgent sensitivity of at least 0.97, while specificity stayed limited. All of these works are in English and concern messages that can wait hours, not a ward where a request may need an answer within minutes.

**Emergency triage and language models.** Machine learning on emergency department records predicts critical outcomes better than the Emergency Severity Index (ESI) [7], [8], and the nurse's free-text triage note alone carries signal: a bag-of-words model reached an AUC of 0.737 and paragraph vectors 0.785 [9], the same sparse-versus-dense comparison we make. These systems read clinician notes and vital signs, not a patient's own words. Language models used for triage err at the extremes. In one study they over-triaged while untrained doctors under-triaged [10]; in another, a consumer health chatbot under-triaged 52% of emergencies, and family members playing symptoms down shifted its answers (odds ratio 11.7) [11]. Online symptom checkers, the older kind of triage engine, gave appropriate triage advice in 57% of cases in 2015 [12] and in about 56% five years later, missing more than 40% of emergencies [13].

**Triage in Turkey.** Turkish studies of triage AI start from structured emergency department data. ChatGPT assigned ESI levels to 50 written scenarios with fair agreement (κ = 0.341) but did well on the most urgent cases (κ = 0.707) [14]. GPT-4, given local triage rules and patient data typed in by a physician, agreed with the reference as well as the triage team did (κ = 0.899 vs 0.893) [15]. Classical classifiers on vital signs and a chief complaint reached about 0.90 accuracy on 510 records [16], and ANKUTRIAGE is a validated rule-based tool in which the nurse picks the complaint from a list [17]. None of these reads text written by the patient.

**Ward requests and nurse calls.** Tzeng [18] surveyed 808 nursing staff on why patients use call lights; bathroom help, pain medication and IV or pump problems lead the list, and we used this ranking to weight topics in our synthetic data. Faster call light response is associated with fewer falls [19], and nurses find it stressful not to know why a patient is calling when they must choose between patients; a short reason helps, but not too much information [20]. In a Turkish maternity hospital, 36,501 call-bell records showed that more calls and slower responses went with lower patient satisfaction [21]. Ongenae et al. [22] gave nurse calls a priority from the patient's risk profile; we found no published system that sets the priority from what the patient says.

**Sorting without deciding.** An algorithm that moved likely intracranial hemorrhage up a radiology worklist cut the median time to diagnosis from 512 to 19 minutes [23], and a later study found that reordering the worklist shortened waits while flags alone did not [24]. Our engine follows the same pattern for ward requests: it changes the order, not the decision.

**Negation and shortcuts.** In English clinical text, negation is usually found with trigger rules such as NegEx [25]; ConText [26] adds whether a finding is historical or hypothetical, which is what our *resolved* variant tests. Language models remain weak on negation [27]. Turkish adds a morphological problem: negation is a suffix inside the verb, and a recent multilingual benchmark suggests that tokenizers do not tell the negation suffix -mA apart from a nominalizer of the same form [28]. Our tone and negation sets are contrast sets [29] and behavioral tests [30]: small edits that should, or should not, change the label. The failures they reveal are shortcut learning [31]. Finally, a classifier can tell which language model wrote a text with 97.1% accuracy [32], so a test set written by the same generator as the training data can reward its style; our test sets were therefore written by other models.

**Turkish language resources.** We chose embedding models from the Turkish benchmark TR-MTEB [33] (a second benchmark, TR-TEB [34], also covers Turkish) and fine-tuned BERTurk [35]. Turkish medical NLP has an inference set translated from English with language models [36] and advice models trained on real patient-doctor exchanges [37], but neither labels urgency. We found no public dataset of real Turkish patient requests with urgency labels. The closest resource is a Kaggle set of Turkish emergency complaints with urgency levels 1-5 and model-written responses [38], which describes itself as realistic rather than real and covers neither request categories nor non-clinical needs. Its author also published Dousery [39], a Llama 3 based Turkish triage model with no published evaluation; it is one of our two competitors, and Llama 3.1 8B Instruct [40] is the other.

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
| Fresh test | 420 | Claude, blind | first blind test |
| Negation bank | 1,146 | Gemini | train only |
| Negation dev | 381 | Gemini | negation fixes |
| Negation test | 348 | Claude Opus + Sonnet, blind | negation, then dev |
| Fresh test 2 | 420 | Claude Sonnet + Haiku, blind | final test |
| Negation test 2 | 348 | Claude Sonnet + Haiku, blind | final negation test |

Three sets exist because of problems found along the way. The first model learned that panicky wording means critical: a calm "annemin dudakları morardı" (my mother's lips turned blue) was easy to miss, while an excited "ACİL battaniye lazım!" (URGENT, I need a blanket!) was flagged critical. The *tone bank* adds calm emergencies and panicky trivia, so tone and urgency are no longer correlated. The protocol (Section III-C) was first drafted after we had seen which Claude-test criticals every model missed, which made its score there optimistic. A separate model instance, which never saw our rules, protocol, errors or test texts, therefore wrote the *fresh* set: one calm, one neutral and one urgent text per slot. Finally, the *negation* set contains 116 contrast groups over 29 symptom topics. Each group has the same request three ways: affirmed (the problem is happening), negated (it is not) and resolved (it is over). Two different Claude models each wrote half from the grid and a slot list alone. For training and for checking fixes, Gemini wrote the same kind of contrast groups as a negation bank and a separate development set. After the first round of negation work, two more sets were written the same way, by Claude Sonnet and Claude Haiku: a second negation set with new slots, and a second general set (*fresh 2*) whose specification left out the topic examples that steer the training generator. From then on the first negation set served as a development set, and the two new sets were scored once, with settings fixed in advance.

### The Engine

The engine runs in layers. Text is first folded (lower case, Turkish letters to ASCII), so "nefes alamıyorum" and "nefes alamiyom" meet. (1) A pressed category button (for example "Ağrı", pain) gives the category directly. (2) A classifier predicts the cell with a confidence. (3) A *protocol*, a readable table of 59 facts (word patterns such as *vomit*, *dark vomit*, *breath*) and 47 ordered lines such as "vomit + (blood or dark vomit) → other_symptom/critical", acts as a safety net: in the chosen *hybrid critical* mode the classifier decides the cell, but a protocol critical line overrides a non-critical answer. (4) 51 safety rules on red-flag phrases ("nefes alamıyorum", "bayıldı", "kan kusuyor") force critical; rules only raise urgency and always win. Rules and protocol facts skip a match that is negated, by a suffix right after the stem ("bayıl-ma-dı", "morar-mı-yor") or by a word right after the phrase ("ağrı yok", "geçti"); phrases that are negative themselves ("nefes alamıyorum") are exempt. Breathing, pain and neuro rules also stop when the message says the problem has passed, while falls, bleeding and self-harm stay critical. (5) Patient context applies, such as the toilet rule above. (6) Flags mark *uncertain* cases and decide which criticals *interrupt*: a doubtful critical tops the board but does not ring. (7) An optional *negation veto*: fine-tuned BERTurk, as the classifier inside the hybrid, may lower a critical from any layer to soon when it gives all critical cells together less than a threshold and a separate *status model* reads the problem as absent or over. The status model is TF-IDF trained on the affirmed, negated and resolved labels of the negation bank, so no word list decides. A vetoed card is flagged for the nurse and never rings; self-harm is never lowered, and falls and bleeding only when the status model reads them as not having happened rather than as over.

Every decision carries its reasons, shown on the board in Turkish: "kural: nefes alamıyorum" (rule), "model %91", "protokol: kusma + koyu kusmuk" (protocol: vomiting + dark vomit).

We compared classifiers: TF-IDF (character 2-5-grams and word 1-2-grams, logistic regression); frozen sentence embeddings (multilingual-e5 base and large [41], bge-m3 [42] and turkish-embedding-model, chosen from TR-MTEB) with logistic regression; fine-tuned BERTurk (cased, uncased and 128k vocabulary; 4 epochs, learning rate 3·10⁻⁵, settings fixed before any run); and soft-voting ensembles that average cell probabilities. We also tested Turkish morphological analysis as model input: Zemberek [43], through its Python port, normalizes informal spelling ("daralmiyo" → "daralmıyor") and tags every word, telling negation ("daral-ma", *neg*) from inability ("al-ama", *unable*); the tags are added to the text so the classifier learns from words and grammar together. All choices were made on the development sets only.

### Competitors

Both competitors ran on a Kaggle GPU on exactly the same texts. Dousery [39], a Llama 3 based Turkish triage model in 4-bit GGUF form, received the raw request with the system prompt from its model card and answers with a level and advice ("ACİL: ..."). Its levels do not match ours, so we mapped them two ways: ACİL as critical and ACİL as soon. Llama 3.1 8B Instruct [40] ran zero-shot with a system prompt that holds what a human labeler gets: every cell's meaning, example topics and the hard-case rules; it answers in JSON. All engines are scored on urgency (critical, soon, routine), the one scale all three produce.

### Metrics

Critical recall comes first. We also report false criticals (non-critical requests ranked critical), under-triage (any level too low), urgency and cell accuracy, false interrupts (non-critical requests that would ring), and for the negation sets the share of negated or resolved requests ranked critical and *inversions*, where a negated twin is ranked above its affirmed request.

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

Llama 3.1 is cautious but misses many emergencies, most often the calm ones: critical recall 52.9% on calm texts, 58.8% neutral and 73.5% urgent, against 94.1%, 94.1% and 100% for our engine. This is the tone shortcut again, in a model we did not train; Ramaswamy et al. found the mirror image in a commercial chatbot, which grew less urgent when family members played symptoms down [11]. Dousery does not sort: it called 337 of 420 requests ACİL, 78 NORMAL and 3 ÇOK ACİL. It also writes diagnoses and tells patients to call 112 (on an earlier 614-text run, a diagnosis in 298 answers and 112 in 393), which breaks the first design principle for a patient-facing device.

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

The fresh set holds about 6 negated or "it is better now" texts in 420, none critical, so the scores above say little about negation. The blind negation set measures it directly (Table V). Before any fix, all engines caught 89-97% of the affirmed criticals but also ranked 35-47% of the negated requests critical, and many of these would ring. Turkish marks negation inside the verb ("bayıl-ma-dı", did not faint), and the critical phrase "nefes ala-mı-yor" (cannot breathe) is itself negative, so to n-grams a negation suffix can look like a sign of emergency. The rules made it worse: matching "bayıl" inside "bayılmadı", they alone flagged about 27% of negated texts.

We made three changes, checked only on the Gemini development set: training on the negation bank, negation-aware rules (Section III-C) and the same check for protocol facts. On the development set every engine then ranked at most 5% of negated texts critical. On the blind set the gains were real but smaller (Table V). The bank and the development set were written by the same model, and TF-IDF in particular had learned Gemini's phrasings of negation rather than negation itself (3.9% on the development set, 24.1% blind). Fine-tuned BERTurk generalized across writers: alone, it ranked 4.3% of negated and 2.8% of resolved requests critical, within our limits, and it already read negation better than TF-IDF before the bank (20.7% vs 37.9%). Negation was missing from the training data, not beyond the model.

The rules are no longer the problem: with or without them, TF-IDF ranks 24.1% of negated texts critical. The remaining tension is between recall and negation. BERTurk alone catches only 89.1% of the affirmed criticals; rules and protocol lift this to 96.9% but bring negated criticals back to 10.3%, mostly through protocol facts. No configuration meets both targets yet. Resolved requests stay higher partly by design, because a fall, vomited blood or a statement of wanting to die stays critical after the patient says it is over; we therefore report negated and resolved separately. Inversions, a negated twin ranked above its affirmed request, were 0-1.7% after the fix except 2.6% for the hybrid TF-IDF. On the fresh set the changes cost no critical recall (hybrid TF-IDF 96.1% before and after, false criticals 4.7% → 3.8%).

Table: Blind Negation Set (116 groups), before / after the fix
| Engine | Crit. recall | Negated → crit. | Resolved → crit. |
|---|---:|---:|---:|
| TF-IDF + rules | 95.3% | 45.7 / 24.1% | 30.6 / 13.9% |
| BERTurk uncased + rules | 92.2% | 34.5 / 6.0% | 24.1 / 13.0% |
| Ensemble + rules | 93.8% | 39.7 / 21.6% | 25.9 / 13.9% |
| Hybrid, TF-IDF | 96.9% | 47.4 / 28.4% | 32.4 / 17.6% |
| Hybrid, BERTurk uncased | 96.9% | 40.5 / 10.3% | 25.9 / 16.7% |
| Hybrid, ensemble | 96.9% | 44.0 / 25.0% | 28.7 / 16.7% |
| TF-IDF alone | 90.6% | 37.9 / 24.1% | 18.5 / 4.6% |
| BERTurk uncased alone | 89.1% | 20.7 / 4.3% | 8.3 / 2.8% |

**Second round: a veto and a second blind set.** The remaining tension suggested letting BERTurk's reading of negation count without giving up the safety layers. With the veto (Section III-C), the development sets showed negated criticals falling from 10.3% to 6.0% and resolved from 16.7% to 6.5% without losing a critical. Without the status model, the veto cost recall, most on calm criticals (96.4% → 82.1%). Morphological tags did not lower negated criticals: the errors left are mostly requests that state the opposite of the alarm ("cevap veriyor, uyanık", he answers, he is awake) rather than negate it, so there is no negation to tag. They did help BERTurk 128k catch more criticals. We stopped there and froze two settings before any blind scoring. Setting A puts BERTurk uncased in the hybrid with the veto; setting B averages BERTurk uncased and BERTurk 128k with morphology. Each was scored once on the two new blind sets (Table VI).

Table: Second Blind Sets, Frozen Settings (Fresh 2: Recall, False Criticals, False Interrupts; Negation 2: Negated and Resolved)
| Setting | Crit. recall | False crit. | False interr. | Negated → crit. | Resolved → crit. |
|---|---:|---:|---:|---:|---:|
| A | 90.2% | 3.1% | 1.3% | 6.9% | 6.0% |
| B | 90.2% | 3.1% | 0.9% | 6.9% | 5.2% |

Negation came close to our limits: 6.9% of negated and 5.2-6.0% of resolved requests ranked critical, against 35-47% before this work, with at most 0.9% inversions and 95.3% recall on the affirmed criticals. Critical recall on the new general set did not: 90.2%, where the same engine scored 95.1% on the first fresh set. That set had guided more than thirteen variants and the new one guided none, so we take 90.2% as the honest number. Of the ten missed criticals, four are vague but alarmed requests ("Babam çok kötü görünüyor", my father looks very bad), a cell both writers flagged as a judgment call, and two are worsening breathlessness. The veto lowered two of the 102 real criticals, one because "değil" in "BABAM İYİ DEĞİL" (my father is NOT well) read as negation; without it, recall would have been 92.2%.

## Demo

The engine runs in a small web application (FastAPI with plain HTML and JavaScript). A replayed ward shift sends scripted requests at a chosen speed. The nurse board orders cards by urgency, then waiting time; each card shows room, bed, the request, a Turkish reason line and badges such as *Kritik*, *Olası kritik* (a critical from a weak guess only, which tops the board without claiming certainty) and *Refakatçi* (companion). Only confident criticals beep. When completing a critical, the nurse answers whether it really was critical. Every event goes to an append-only log protected from edits; in real use, these answers would measure the false-alarm rate on real requests, which synthetic data cannot.

## Discussion

**What worked.** A plain classifier with a readable safety layer beat both a general 8B language model and a published medical model on this task. The task is narrow and well defined, and a model trained on thousands of examples of exactly this task has an advantage over one prompted to do it. The protocol matters less for its numbers than for its form: a nurse can read "vomit + dark vomit → critical", disagree and change it.

**What tone and negation taught us.** Both our first model and Llama 3.1 treated calm wording as a sign of low urgency, a dangerous bias because seriously ill patients are often quiet, and invisible unless tested. Negation is the same kind of blind spot: it was absent from the training data and almost absent from the test sets, so no score showed it until a dedicated set was written. Each targeted test set we added found a weakness the general sets could not. For negation the cause is partly Turkish morphology [28]; NegEx-style handling in our rules [25], adapted to suffixes inside the verb, and negated training examples halved the errors. The development set promised more than the blind set delivered: a development set by the same writer as the training data flatters, which is the generator-style problem [32] inside our own pipeline.

**Contamination.** The protocol was first written after seeing test errors. Instead of reporting that score, we wrote a new test set blind to the design and reported only that. We think this is the most important methodological choice in the project, and we followed it again for negation, using a Gemini-written development set for fixes and keeping the Claude-written negation set blind. It paid off a second time: a general set written after all tuning put critical recall about five points below the first fresh set, which had quietly become a development set.

**Why not just use a language model?** A larger model with few-shot examples might do much better than our zero-shot baseline [5], [6]. But general models also miss emergencies [11], and a ward device that sends patient words to a cloud service raises privacy and availability questions, and Dousery shows a second risk: a medical model's habit of advising and diagnosing is hard to switch off. Our engine runs on an ordinary laptop CPU without network access and cannot say anything it was not written to say.

## Limitations

The grid, labels and data are ours, and the competitors were not built for our grid, so all comparisons are on home ground. No patient wrote any of these texts, and language models share habits: all test sets come from language models and one specification, so a new blind set may resemble the old ones more than real ward messages do, and even our blind numbers may be optimistic. No nurse has checked the grid, the labels or the protocol; a nursing student labeling about 100 texts would be the first step. Each set holds about 100 critical texts, so one text moves critical recall by about one point, and a negation variant by about 0.9 points. Negation is reduced, not solved, and critical recall is below our target. Finally, we did not measure what matters most: whether sorting requests changes response times or outcomes on a real ward.

## Future Work

**Critical recall.** The engine reached 90.2% on the second blind set, below our 95% target. The misses point to two places: vague but alarmed requests, where the line between critical and soon needs a nurse's judgement in the labeling guide, and worsening breathlessness. Any change has to be scored on a new blind set again.

**Negation.** The negated requests still ranked critical mostly state the opposite of the alarm instead of negating it. Such requests are rare on a ward, and some are ambiguous there ("uyandı", woke up, can itself be urgent for a patient in a coma), so we stopped before tuning for them.

**Voice.** In a preliminary test, synthetic voices read the test texts and Whisper [44] transcribed them. We do not report its numbers: synthetic speech is much easier to recognize than elderly, weak or accented patients on a real ward, and recognition can drop a negation ("nefes alamıyor", cannot breathe, heard as "nefes alıyor", is breathing), which turns an emergency into a calm request. Voice input needs real recordings before any claim.

**Validation.** Nurse validation of the grid and about 100 labels, and real requests from a real ward, remain the most valuable next steps.

## Conclusion

A small, explainable engine can sort Turkish ward requests and put most emergencies at the top of a nurse's board, and it does so more safely than the two existing engines we could test. Blind test sets kept the claims honest. A dedicated negation set showed that negated symptoms were often ranked critical; negated training examples, negation-aware rules and a BERTurk veto brought this from 35-47% to 6.9%. A second general set, written after all tuning, put critical recall at 90.2%, below the 96% the first set had suggested. The engine is a working baseline with room for improvement, not a finished system; the Future Work section lists the next steps.

## Acknowledgment

All training and test texts were generated by large language models (Gemini and Claude), as described in Section III-B. AI coding assistance was used to build the software. [Adjust to the course's disclosure rules.]

## References

1. J. I. Westbrook, A. Woods, M. I. Rob, W. T. M. Dunsmuir, and R. O. Day, "Association of interruptions with an increased risk and severity of medication administration errors," *Archives of Internal Medicine*, vol. 170, no. 8, pp. 683-690, 2010.
2. S. Sendelbach and M. Funk, "Alarm fatigue: a patient safety concern," *AACN Advanced Critical Care*, vol. 24, no. 4, pp. 378-386, 2013.
3. S. Si, R. Wang, J. Wosik, H. Zhang, D. Dov, G. Wang, R. Henao, and L. Carin, "Students need more attention: BERT-based attention model for small data with application to automatic patient message triage," in *Proc. Machine Learning for Healthcare (MLHC)*, 2020, arXiv:2006.11991.
4. J. Gatto, P. Seegmiller, T. Burdick, P. Resnik, R. Rahat, S. DeLozier, and S. M. Preum, "Medical triage as pairwise ranking: a benchmark for urgency in patient portal messages," arXiv:2601.13178, 2026.
5. L. Zhou and J. Li, "Few-shot large language models for actionable triage categorization of online patient inquiries," arXiv:2605.15680, 2026.
6. V. Moura Junior et al., "Cloud vs. on-premise large language models for urgent patient-portal message screening: a comparative evaluation," *npj Digital Medicine*, 2026, doi: 10.1038/s41746-026-03477-6.
7. S. Levin et al., "Machine-learning-based electronic triage more accurately differentiates patients with respect to clinical outcomes compared with the Emergency Severity Index," *Annals of Emergency Medicine*, vol. 71, no. 5, pp. 565-574, 2018.
8. Y. Raita, T. Goto, M. K. Faridi, D. F. M. Brown, C. A. Camargo Jr., and K. Hasegawa, "Emergency department triage prediction of clinical outcomes using machine learning models," *Critical Care*, vol. 23, art. 64, 2019.
9. N. W. Sterling, R. E. Patzer, M. Di, and J. D. Schrager, "Prediction of emergency department patient disposition based on natural language processing of triage notes," *International Journal of Medical Informatics*, vol. 129, pp. 184-188, 2019.
10. L. Masanneck et al., "Triage performance across large language models, ChatGPT, and untrained doctors in emergency medicine: comparative study," *Journal of Medical Internet Research*, vol. 26, art. e53297, 2024.
11. A. Ramaswamy et al., "ChatGPT Health performance in a structured test of triage recommendations," *Nature Medicine*, vol. 32, no. 5, pp. 1671-1675, 2026.
12. H. L. Semigran, J. A. Linder, C. Gidengil, and A. Mehrotra, "Evaluation of symptom checkers for self diagnosis and triage: audit study," *BMJ*, vol. 351, art. h3480, 2015.
13. M. L. Schmieding, M. Kopka, K. Schmidt, S. Schulz-Niethammer, F. Balzer, and M. A. Feufel, "Triage accuracy of symptom checker apps: 5-year follow-up evaluation," *Journal of Medical Internet Research*, vol. 24, no. 5, art. e31810, 2022.
14. İ. Sarbay, G. Bozdereli Berikol, and İ. U. Özturan, "Performance of emergency triage prediction of an open access natural language processing based chatbot application (ChatGPT): a preliminary, scenario-based cross-sectional study," *Turkish Journal of Emergency Medicine*, vol. 23, no. 3, pp. 156-161, 2023.
15. S. Paslı, A. S. Şahin, M. F. Beşer, H. Topçuoğlu, M. Yadigaroğlu, and M. İmamoğlu, "Assessing the precision of artificial intelligence in ED triage decisions: insights from a study with ChatGPT," *American Journal of Emergency Medicine*, vol. 78, pp. 170-175, 2024.
16. A. Ş. Akan, S. Kucuk, Ş. Yakar, M. Tutam, H. Esen, and İ. Toker, "Artificial intelligence-driven triage in emergency departments: a comparative study of machine learning approaches," *Revista da Associação Médica Brasileira*, vol. 72, no. 9, 2026.
17. A. Koca, O. Polat, A. B. Oğuz et al., "Reliability and validity of a new computer-based triage decision support tool: ANKUTRIAGE," *Disaster Medicine and Public Health Preparedness*, vol. 17, art. e162, 2023.
18. H.-M. Tzeng, "Perspectives of staff nurses of the reasons for and the nature of patient-initiated call lights: an exploratory survey study in four USA hospitals," *BMC Health Services Research*, vol. 10, art. 52, 2010.
19. H.-M. Tzeng, M. G. Titler, D. L. Ronis, and C.-Y. Yin, "The contribution of staff call light response time to fall and injurious fall rates: an exploratory study in four US hospitals using archived hospital data," *BMC Health Services Research*, vol. 12, art. 84, 2012.
20. J. Klemets and P. Toussaint, "Does revealing contextual knowledge of the patient's intention help nurses' handling of nurse calls?" *International Journal of Medical Informatics*, vol. 86, pp. 1-9, 2016.
21. A. Özkan and A. Hiçerimez, "Kadın doğum hastanesi hemşire çağrı zili kullanımı ile hasta memnuniyeti ve düşen hasta sayısı arasındaki ilişki," *Sağlık Akademisyenleri Dergisi*, vol. 10, no. 2, pp. 207-214, 2023.
22. F. Ongenae et al., "An ontology-based nurse call management system (oNCS) with probabilistic priority assessment," *BMC Health Services Research*, vol. 11, art. 26, 2011.
23. M. R. Arbabshirani et al., "Advanced machine learning in action: identification of intracranial hemorrhage on computed tomography scans of the head with clinical workflow integration," *npj Digital Medicine*, vol. 1, art. 9, 2018.
24. T. J. O'Neill et al., "Active reprioritization of the reading worklist using artificial intelligence has a beneficial effect on the turnaround time for interpretation of head CT with intracranial hemorrhage," *Radiology: Artificial Intelligence*, vol. 3, no. 2, art. e200024, 2021.
25. W. W. Chapman, W. Bridewell, P. Hanbury, G. F. Cooper, and B. G. Buchanan, "A simple algorithm for identifying negated findings and diseases in discharge summaries," *Journal of Biomedical Informatics*, vol. 34, no. 5, pp. 301-310, 2001.
26. H. Harkema, J. N. Dowling, T. Thornblade, and W. W. Chapman, "ConText: an algorithm for determining negation, experiencer, and temporal status from clinical reports," *Journal of Biomedical Informatics*, vol. 42, no. 5, pp. 839-851, 2009.
27. T. H. Truong, T. Baldwin, K. Verspoor, and T. Cohn, "Language models are not naysayers: an analysis of language models on negation benchmarks," in *Proc. 12th Joint Conf. Lexical and Computational Semantics (\*SEM)*, 2023, pp. 101-114.
28. A. B. Güven, A. Rogers, L. Weissweiler, J. Nivre, and R. van der Goot, "BLiMPPI: benchmark of linguistic minimal pairs for polarity items," arXiv:2610.13607, 2026.
29. M. Gardner et al., "Evaluating models' local decision boundaries via contrast sets," in *Findings of the Association for Computational Linguistics: EMNLP 2020*, 2020, pp. 1307-1323.
30. M. T. Ribeiro, T. Wu, C. Guestrin, and S. Singh, "Beyond accuracy: behavioral testing of NLP models with CheckList," in *Proc. 58th Annu. Meeting of the Association for Computational Linguistics*, 2020, pp. 4902-4912.
31. R. Geirhos, J.-H. Jacobsen, C. Michaelis, R. Zemel, W. Brendel, M. Bethge, and F. A. Wichmann, "Shortcut learning in deep neural networks," *Nature Machine Intelligence*, 2020, doi: 10.1038/s42256-020-00257-z.
32. M. Sun, Y. Yin, Z. Xu, J. Z. Kolter, and Z. Liu, "Idiosyncrasies in large language models," in *Proc. 42nd Int. Conf. Machine Learning (ICML)*, 2025, arXiv:2502.12150.
33. M. S. Baysan and T. Güngör, "TR-MTEB: a comprehensive benchmark and embedding model suite for Turkish sentence representations," in *Findings of the Association for Computational Linguistics: EMNLP 2025*, Suzhou, China, Nov. 2025, pp. 8867-8887.
34. O. Arslan et al., "TR-TEB: Turkish text embedding benchmark," in *Proc. 15th Language Resources and Evaluation Conf. (LREC)*, 2026, pp. 11028-11044.
35. S. Schweter, "BERTurk: BERT models for Turkish," Zenodo, 2020, doi: 10.5281/zenodo.3770924.
36. İ. Ü. Oğul, F. Soygazi, and B. Ergenç Bostanoğlu, "TurkMedNLI: a Turkish medical natural language inference dataset through large language model based translation," *PeerJ Computer Science*, vol. 11, art. cs-2662, 2025.
37. M. A. Bayram, B. Diri, and S. Yıldırım, "Healthcare-focused Turkish medical LLM: training on real patient-doctor question-answer data for enhanced medical insight," *ACM Transactions on Asian and Low-Resource Language Information Processing*, vol. 24, no. 11, pp. 1-13, 2025.
38. D. Yarar, "Turkish medical emergency triage dataset," Kaggle, 2025. [Online]. Available: https://www.kaggle.com/datasets/doguseryarar/turkish-medical-emergency-triage-dataset
39. D. Yarar, "turkish-medical-triage-llama3-gguf," Hugging Face model card, 2024. [Online]. Available: https://huggingface.co/dousery/turkish-medical-triage-llama3-gguf
40. A. Grattafiori et al., "The Llama 3 herd of models," arXiv:2407.21783, 2024.
41. L. Wang, N. Yang, X. Huang, L. Yang, R. Majumder, and F. Wei, "Multilingual E5 text embeddings: a technical report," arXiv:2402.05672, 2024.
42. J. Chen, S. Xiao, P. Zhang, K. Luo, D. Lian, and Z. Liu, "BGE M3-Embedding: multi-lingual, multi-functionality, multi-granularity text embeddings through self-knowledge distillation," arXiv:2402.03216, 2024.
43. Zemberek-NLP, "NLP tools for Turkish," GitHub repository; Python port: zemberek-python (Loodos). [Online]. Available: https://github.com/ahmetaa/zemberek-nlp
44. A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey, and I. Sutskever, "Robust speech recognition via large-scale weak supervision," in *Proc. 40th Int. Conf. Machine Learning (ICML)*, 2023, pp. 28492-28518.
