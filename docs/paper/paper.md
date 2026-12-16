title: Sorting, Not Deciding: A Turkish Triage Engine for Ward Patient Requests
authors: [Author Name]
header: AI IN HEALTHCARE, COURSE PROJECT, 2026
abstract: A ward call button tells the nurse that someone needs them, but not why. We built an engine that reads a short Turkish request typed at the bedside and sorts it into one of 28 cells (category × urgency) so that a nurse board can put emergencies first. The engine never diagnoses, never asks the patient follow-up questions and never decides care: it only orders and flags. It combines a classifier, 51 hand-written safety rules and a readable 47-line protocol. We found no public dataset of real Turkish patient requests with urgency labels, so we generated synthetic data and kept test sets written blind to our design. On the first such set (420 texts) our first engine, a TF-IDF classifier with rules and protocol, catches 96.1% of critical requests with 3.8% false criticals, while Llama 3.1 8B (zero-shot) catches 61.8% (59.8% on a second blind set) and Dousery, a published Turkish medical triage model, calls about 80% of all requests urgent. A blind set of negation contrast groups exposed the main weakness: before any negation work the first engine ranked 47.4% of negated symptoms ("bayılmadı", did not faint) as critical. Our final engine adds negated training examples, negation-aware rules and fine-tuned BERTurk as the classifier. Its gain is in negation, not recall: on a second blind negation set it ranks 9.5% of negated requests critical, where the first engine ranks 46.6% before and 29.3% after the same negation work, and on a second blind general set, written after all tuning, it catches 92.2% of critical requests (95% interval 86-97%) with 3.1% false criticals, close to the first engine's 91.2% and below our 95% target. An optional veto by BERTurk brings negated criticals to 6.9% but loses two real criticals. All labels and data are ours and no nurse has validated them yet.
index_terms: Clinical decision support, negation, nurse call system, synthetic data, text classification, triage, Turkish natural language processing.
---

## Introduction

On a hospital ward, a patient who needs something presses a call button. A light comes on at the nurse station, and a nurse walks to the room to find out what is wrong. The call carries no content: a request for water and a patient who cannot breathe look the same until someone arrives. When several calls come at once, the order in which they are answered depends on who is free and which light they see first.

If the request carried a few words ("nefes alamıyorum", I cannot breathe; "su alabilir miyim", may I have water), the calls could be sorted before anyone walks. This is the task of this work: a **triage engine** that reads a short Turkish request and places it in a grid of categories and urgency levels, so that a nurse board shows emergencies first and gives the nurse a reason for each position.

Two design principles shaped the engine. First, *sort, never decide*: the engine orders and flags; it does not diagnose, does not advise patients and does not replace the nurse's judgement. Second, *never question the patient*: asking follow-up questions is the nurse's job, and an automated dialogue slows a patient down at the worst moment. A third principle governs alarms: *order generously, interrupt carefully*. Interruptions harm nursing work; each interruption during medication administration was associated with about a 12.7% increase in clinical errors [1]. Alarms that ring too often stop being heard: 72-99% of clinical alarms are false, and alarm fatigue has been linked to patient deaths [2]. So every likely critical request goes to the top of the board, but only confident ones make a sound.

The main metric is **critical recall**, the share of truly critical requests the engine ranks critical. A missed critical is the worst error; a false critical costs a walk. False criticals still matter, because a board where everything is red sorts nothing.

Our contributions are: (1) a grid of 12 request categories and 28 category-urgency cells for a Turkish internal medicine ward, with labeling rules for hard cases; (2) synthetic Turkish data, including a *tone bank* that breaks the shortcut "panicky wording means critical", a *fresh* test set written blind to our design, a blind *negation* test set and a negation training bank; (3) a hybrid engine of classifier, safety rules and a nurse-readable protocol, where every decision names its reason; (4) a head-to-head comparison with two existing engines on the same texts; (5) a negation study with blind contrast-group test sets, negated training examples, negation-aware rules and fine-tuned BERTurk, an optional veto confirmed by a learned status model, and Turkish morphological analysis tested as model input; and (6) a working demo with a replayed ward shift.

## Related Work

**Triage of patient-written messages.** Si et al. [3] classified 1,756 English portal messages into three urgency levels; only about 10% were urgent, so they reported macro-F1 rather than accuracy. PMR-Bench [4] frames portal-message triage as pairwise ranking (which of two messages is more urgent), with 1,569 unique messages and over 2,000 test pairs, some paired with real health-record data. Zhou and Li [5] sorted real English online health inquiries into four action classes and compared TF-IDF and BioBERT baselines with six prompted language models at 0, 4 and 12 shots. Claude Haiku 4.5 with 12 shots had the best macro-F1 (0.475, against 0.378 for BioBERT), GPT-4o-mini with 12 shots the best urgent-or-higher recall (0.984), and the urgent class stayed the hardest for every model. Moura Junior et al. [6] compared six language models on real portal messages; four, one of them small enough to run on site, reached an urgent sensitivity of at least 0.97, while specificity stayed limited. Ngao et al. [7] detected urgency in multilingual text messages from pregnant and postpartum women in Kenya to help nurses respond; their best models did not reach the threshold for clinical usefulness they had set. All of these works concern messages that can wait hours, not a ward where a request may need an answer within minutes, and none is in Turkish.

**Emergency triage and language models.** Machine learning on emergency department records predicts critical outcomes better than the Emergency Severity Index (ESI) [8], [9], and the nurse's free-text triage note alone carries signal: a bag-of-words model reached an AUC of 0.737 and paragraph vectors 0.785 [10], the same sparse-versus-dense comparison we make. These systems read clinician notes and vital signs, not a patient's own words. Language models used for triage err at the extremes. In one study they over-triaged while untrained doctors under-triaged [11]; in another, a consumer health chatbot under-triaged 52% of emergencies, and family members playing symptoms down shifted its answers in edge cases (odds ratio 11.7) [12], although a later analysis argues that such rates depend heavily on the test format [13]. Online symptom checkers, the older kind of triage engine, gave appropriate triage advice in 57% of cases in 2015 [14] and in about 56% five years later, missing more than 40% of emergencies [15].

**Triage in Turkey.** Turkish studies of triage AI start from structured emergency department data. ChatGPT assigned ESI levels to 50 written scenarios with fair agreement (κ = 0.341) but did well on the most urgent cases (κ = 0.707) [16]. GPT-4, given local triage rules and patient data typed in by a physician, agreed with the reference as well as the triage team did (κ = 0.899 vs 0.893) [17]. Classical classifiers on vital signs and a chief complaint reached about 0.90 accuracy on 510 records [18], and ANKUTRIAGE is a validated rule-based tool in which the nurse picks the complaint from a list [19]. The closest text work predicted triage levels for 116,814 visits from vital signs and free-text chief complaints recorded by triage nurses; its best macro-F1 was 0.543, and a Turkish biomedical BERT gave no advantage [20]. None of these reads text written by the patient.

**Ward requests and nurse calls.** Tzeng [21] surveyed 808 nursing staff on why patients use call lights; bathroom help, pain medication and IV or pump problems lead the list, and we used this ranking to weight topics in our synthetic data. Faster call light response is associated with fewer falls [22], and nurses find it stressful not to know why a patient is calling when they must choose between patients; a short reason helps, but not too much information [23]. In a Turkish maternity hospital, 36,501 call-bell records showed that more calls and slower responses went with lower patient satisfaction [24]. Ongenae et al. [25] gave nurse calls a priority from the patient's risk profile. Sayyad Liyakat [26] describes a bedside voice system that maps spoken requests in Hindi, English and Marathi to six intents and three priority levels, with accuracy self-reported from a 10-bed trial. To our knowledge no evaluated system sorts Turkish ward requests.

**Sorting without deciding.** An algorithm that moved likely intracranial hemorrhage up a radiology worklist cut the median time to diagnosis from 512 to 19 minutes [27], and a later study found that reordering the worklist shortened waits while flags alone did not [28]. Our engine follows the same pattern for ward requests: it changes the order, not the decision.

**Negation and shortcuts.** In English clinical text, negation is usually found with trigger rules such as NegEx [29]; ConText [30] adds whether a finding is historical or hypothetical, which is what our *resolved* variant tests. Language models remain weak on negation [31]. Turkish adds a morphological problem: negation is a suffix inside the verb, and the authors of a recent multilingual benchmark hypothesize, from how tokenizers segment it, that models do not tell the negation suffix -mA apart from a nominalizer of the same form [32]. Our tone and negation sets are contrast sets [33] and behavioral tests [34]: small edits that should, or should not, change the label. The failures they reveal are shortcut learning [35]. Finally, a classifier can tell which language model wrote a text with 97.1% accuracy [36], so a test set written by the same generator as the training data can reward its style; our test sets were therefore written by other models.

**Turkish language resources.** We chose embedding models from the Turkish benchmark TR-MTEB [37] (a second benchmark, TR-TEB [38], also covers Turkish) and fine-tuned BERTurk [39]. Turkish medical NLP has an inference set translated from English with language models [40] and advice models trained on real patient-doctor exchanges [41], but neither labels urgency. We found no public dataset of real Turkish patient requests with urgency labels. The closest resource is a Kaggle set of Turkish emergency complaints with urgency levels 1-5 and model-written responses [42], which describes itself as realistic rather than real and covers neither request categories nor non-clinical needs. Its author also published Dousery [43], a Llama 3 based Turkish triage model with no published evaluation; it is one of our two competitors, and Llama 3.1 8B Instruct [44] is the other.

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

The engine runs in layers. Text is first folded (lower case, Turkish letters to ASCII), so "nefes alamıyorum" and "nefes alamiyom" meet. (1) A pressed category button (for example "Ağrı", pain) gives the category directly. (2) A classifier predicts the cell with a confidence. (3) A *protocol*, a readable table of 59 facts (word patterns such as *vomit*, *dark vomit*, *breath*) and 47 ordered lines such as "vomit + (blood or dark vomit) → other_symptom/critical", acts as a safety net: in the chosen *hybrid critical* mode the classifier decides the cell, but a protocol critical line overrides a non-critical answer. (4) 51 safety rules on red-flag phrases ("nefes alamıyorum", "bayıldı", "kan kusuyor") force critical; rules only raise urgency, and only the optional veto (7) can lower them. Rules and protocol facts skip a match that is negated, by a suffix right after the stem ("bayıl-ma-dı", "morar-mı-yor") or by a word right after the phrase ("ağrı yok", "geçti"); phrases that are negative themselves ("nefes alamıyorum") are exempt. Breathing, pain and neuro rules also stop when the message says the problem has passed, while falls, bleeding and self-harm stay critical. (5) Patient context applies, such as the toilet rule above. (6) Flags mark *uncertain* cases and decide which criticals *interrupt*: a critical rings only when the classifier itself calls it critical and either a rule agrees or the classifier's confidence is at least 0.9; any other critical tops the board without a sound. (7) An optional *negation veto*: fine-tuned BERTurk, as the classifier inside the hybrid, may lower a critical from any layer to soon when it gives all critical cells together less than a threshold (0.3, or 0.5 in setting B below) and a separate *status model* reads the problem as absent or over with a probability of at least 0.5. The status model is TF-IDF trained on the affirmed, negated and resolved labels of the negation bank, so no word list decides. A vetoed card is flagged for the nurse and never rings; self-harm is never lowered, and falls and bleeding only when the status model reads them as not having happened rather than as over.

Every decision carries its reasons, shown on the board in Turkish: "kural: nefes alamıyorum" (rule), "model %91", "protokol: kusma + koyu kusmuk" (protocol: vomiting + dark vomit).

We compared classifiers: TF-IDF (character 2-5-grams and word 1-2-grams, logistic regression); frozen sentence embeddings (multilingual-e5 base and large [45], bge-m3 [46] and turkish-embedding-model, chosen from TR-MTEB) with logistic regression; fine-tuned BERTurk (cased, uncased and 128k vocabulary; 4 epochs, learning rate 3·10⁻⁵, settings fixed before any run); and soft-voting ensembles that average cell probabilities. We also tested Turkish morphological analysis as model input: Zemberek [47], through its Python port, normalizes informal spelling ("daralmiyo" → "daralmıyor") and tags every word, telling negation ("daral-ma", *neg*) from inability ("al-ama", *unable*); the tags are added to the text so the classifier learns from words and grammar together. All choices were made on the development sets only. We call the TF-IDF hybrid (classifier, protocol and rules) the *first engine*; it also runs the demo. The *final engine* is setting A of Section IV-E without the veto: the same layers with BERTurk uncased as the classifier and the negation work. The veto (7) is an optional module, off in the final engine. Models are dbmdz/bert-base-turkish-uncased and dbmdz/bert-base-turkish-128k-cased; prompts, specifications, code and every run's record are in the project repository [Repository link].

### Competitors

Both competitors ran on a Kaggle GPU on exactly the same texts. Dousery [43], a Llama 3 based Turkish triage model in 4-bit GGUF form, received the raw request with the system prompt from its model card and answers with a level and advice ("ACİL: ..."). Its levels do not match ours, so we mapped them two ways: ACİL as critical and ACİL as soon. Llama 3.1 8B Instruct [44] (4-bit GGUF, temperature 0) ran zero-shot with a system prompt that holds what a human labeler gets: every cell's meaning, example topics and the hard-case rules; it answers in JSON. All engines are scored on urgency (critical, soon, routine), the one scale all three produce.

### Metrics

Critical recall comes first. We also report false criticals (non-critical requests ranked critical), under-triage (any level too low), urgency and cell accuracy, the share of true criticals that ring, false interrupts (non-critical requests that would ring), and for the negation sets the share of negated or resolved requests ranked critical and *inversions*, where a negated twin is ranked above its affirmed request. The three tones of a slot, or the three variants of a contrast group, are not independent, so 95% intervals come from a bootstrap that resamples whole slots or groups (10,000 draws); each general test set holds only 34 critical slots. Before testing we set targets: on the general sets, critical recall of at least 95%, at most 5% false criticals and no false interrupts; on the negation sets, at most 5% of negated and at most 5% of resolved requests ranked critical, and at most 2% inversions.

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

On the fresh set the hybrid raised critical recall from 89.2% (TF-IDF and rules) to 96.1% for about one point more false criticals, with no false interrupts. The gain held on texts nobody had seen, so the protocol adds real knowledge rather than patches for known errors. Table III compares the first engine, after the negation fix of Section IV-E, with the competitors.

Table: Fresh Test Set, Urgency Scale (n = 420); Our First Engine after the Negation Fix
| Engine | Crit. recall | False crit. | Urg. acc. | Cell acc. |
|---|---:|---:|---:|---:|
| **Ours, first engine** | **96.1%** | 3.8% | **90.5%** | **87.1%** |
| Llama 3.1 8B | 61.8% | 3.1% | 73.1% | 58.3% |
| Dousery, ACİL = crit. | 100% | 74.8% | 42.1% | |
| Dousery, ACİL = soon | 2.9% | 0% | 50.7% | |

Llama 3.1 is cautious but misses many emergencies, most often the calm ones: critical recall 52.9% on calm texts, 58.8% neutral and 73.5% urgent, against 94.1%, 94.1% and 100% for our engine. This is the tone shortcut again, in a model we did not train; Ramaswamy et al. found the mirror image in a commercial chatbot, which grew less urgent when family members played symptoms down [12]. Dousery does not sort: it called 337 of 420 requests ACİL, 78 NORMAL and 3 ÇOK ACİL. It also writes diagnoses and tells patients to call 112 (on an earlier 614-text run, a diagnosis in 298 answers and 112 in 393), which breaks the first design principle for a patient-facing device.

### BERTurk and Ensembles

Table IV compares stronger classifiers with the same splits, rules on top in every row, before the negation work. The hybrid over a three-model ensemble (TF-IDF, turkish-embedding-model and bge-m3) was the best engine at this stage: it keeps the demo engine's critical recall, nearly halves false criticals and under-triage, and gets six more points of cells right. It was also best on the development set (96.7% vs 96.0%), a margin of about two texts. BERTurk alone gets more cells right than TF-IDF with fewer false criticals but catches no more criticals. The ensemble needs torch and about 2.5 GB of models, so the demo still runs the TF-IDF hybrid; the negation work (Section IV-E) later favored BERTurk.

Table: Classifiers on the Fresh Set (rules on top), before the Negation Fix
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

The fresh set holds about 6 negated or "it is better now" texts in 420, none critical, so the scores above say little about negation. The blind negation set measures it directly (Table V). Before any fix, all engines caught 89-97% of the affirmed criticals, but every engine with safety rules also ranked 34-47% of the negated requests critical, and many of these would ring; even BERTurk alone ranked 20.7% critical. Turkish marks negation inside the verb ("bayıl-ma-dı", did not faint), and the critical phrase "nefes ala-mı-yor" (cannot breathe) is itself negative, so to n-grams a negation suffix can look like a sign of emergency. The rules made it worse: matching "bayıl" inside "bayılmadı", they alone flagged about 27% of negated texts.

We made three changes, checked only on the Gemini development set: training on the negation bank, negation-aware rules (Section III-C) and the same check for protocol facts. On the development set every engine then ranked at most 5% of negated texts critical. On the blind set the gains were real but smaller (Table V). The bank and the development set were written by the same model, and TF-IDF in particular had learned Gemini's phrasings of negation rather than negation itself (3.9% on the development set, 24.1% blind). Fine-tuned BERTurk generalized across writers: alone, it ranked 4.3% of negated and 2.8% of resolved requests critical, within our limits, and it already read negation better than TF-IDF before the bank (20.7% vs 37.9%). Negation was missing from the training data, not beyond the model.

The rules are no longer the problem: with or without them, TF-IDF ranks 24.1% of negated texts critical. The remaining tension is between recall and negation. BERTurk alone catches only 89.1% of the affirmed criticals; rules and protocol lift this to 96.9% but bring negated criticals back to 10.3%, mostly through protocol facts. No configuration meets both targets yet. Resolved requests stay higher partly by design, because a fall, vomited blood or a statement of wanting to die stays critical after the patient says it is over; we therefore report negated and resolved separately. In this first set, 8 resolved texts are labeled critical for that reason, so resolved rates are over the other 108; in the second set, every negated and resolved text is labeled non-critical. Inversions, a negated twin ranked above its affirmed request, were 0-1.7% after the fix except 2.6% for the hybrid TF-IDF. On the fresh set the changes cost no critical recall (hybrid TF-IDF 96.1% before and after, false criticals 4.7% → 3.8%).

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

**Second round: a veto and a second blind set.** The remaining tension suggested letting BERTurk's reading of negation count without giving up the safety layers. With the veto (Section III-C), the development sets showed negated criticals falling from 10.3% to 6.0% and resolved from 16.7% to 6.5% without losing a critical. Without the status model, the veto cost recall, most on calm criticals (96.4% → 82.1%). Morphological tags did not lower negated criticals: the errors left are mostly requests that state the opposite of the alarm ("cevap veriyor, uyanık", he answers, he is awake) rather than negate it, so there is no negation to tag. They did help BERTurk 128k catch more criticals. We stopped there and froze two settings before any blind scoring. Setting A puts BERTurk uncased in the hybrid with the veto; setting B averages BERTurk uncased and BERTurk 128k with morphology. Each was scored once on the two new blind sets (Table VI). Both were frozen with the veto on; because the veto then cost real criticals (below), we take setting A without the veto as the final engine and report both.

Table: Second Blind Sets (Fresh 2: Recall, False Criticals, False Interrupts; Negation 2: Negated and Resolved)
| Engine | Crit. recall | False crit. | False interr. | Negated → crit. | Resolved → crit. |
|---|---:|---:|---:|---:|---:|
| **Final engine (A, veto off)** | **92.2%** | 3.1% | 1.3% | 9.5% | 18.1% |
| A, veto on | 90.2% | 3.1% | 1.3% | 6.9% | 6.0% |
| B, veto on | 90.2% | 3.1% | 0.9% | 6.9% | 5.2% |
| B, veto off | 92.2% | 3.1% | 0.9% | 11.2% | 17.2% |
| First engine | 91.2% | 3.8% | 0.9% | 29.3% | 18.1% |
| First engine, before negation work | 93.1% | 3.5% | 0.9% | 46.6% | 35.3% |
| Hybrid, ensemble | 91.2% | 3.1% | 0.9% | 17.2% | 17.2% |
| Llama 3.1 8B | 59.8% | 5.7% | | | |
| Dousery, ACİL = crit. | 100% | 78.6% | | | |
| Dousery, ACİL = soon | 5.9% | 0.6% | | | |

Negation improved but stayed above our 5% targets. The final engine ranks 9.5% of negated requests critical (95% interval 4.3-15.5%), where the first engine ranks 46.6% before and 29.3% after the negation work, with no inverted negated twins (1.7% of resolved ones) and 95.3% recall on the affirmed criticals. Counting only the 64 groups whose affirmed request is critical, where a wrong critical is most likely, 17.2% (11 of 64) of negated requests were ranked critical. Resolved requests reached 18.1%: 10 of these 21 are falls, vomited blood and statements of wanting to die, which the engine keeps critical by design while this set's writers labeled them non-critical, and most others are past fainting, unresponsiveness or swelling that the rules did not read as over. Table VI also shows our older engines and the competitors after the fact; they were not candidates, nothing was tuned on these sets, and the competitors ran on the general set only.

Critical recall on the new general set did not reach our target: 92.2% (95% interval 86.3-97.1%), with 3.6% under-triage. The same engine had caught 95.1% on the first fresh set, which had guided more than thirteen variants. The interval of the difference runs from -4.9 to +10.8 points, so the drop may be chance; the new set also had other writers and a specification without topic examples, so it may simply be harder. We report 92.2% as the number for an unseen set. All our engines in Table VI caught 90-93% of these criticals, within about three texts of each other, so the final engine's gain over the first engine is in negation, not recall. The competitors repeated their pattern from the first set: Llama 3.1 caught 59.8% of criticals and only 41.2% of the calm ones, and Dousery called 344 of 420 requests ACİL and mentioned 112 in 255 answers. Of the eight criticals the final engine missed, three are vague but alarmed requests ("Babam çok kötü görünüyor", my father looks very bad), a cell both writers flagged as a judgment call; the others are breathlessness worsening under oxygen, bleeding from stitches, a sudden worst-ever headache, a faint the patient has partly come out of, and sudden disorientation.

Of all 102 criticals, 67.6% would ring, 24.5% would top the board without a sound, and 7.8% were missed. A silent critical was either raised by a rule the classifier did not agree with, or called critical by the classifier with less than 0.9 confidence and no rule matching. On the development set this cutoff rings 72.8% of criticals for 2.0% false interrupts; 0.8 would ring 80.9% for 2.1%, and 0.7 would ring 84.9% for 2.7%. The cutoff was fixed before these tests, so we keep 0.9 here and will set it on the development set before the next blind set.

With the veto on, setting A lowered two of the 102 real criticals (recall 90.2%), one because "değil" in "BABAM İYİ DEĞİL" (my father is NOT well) read as negation. In return it spared 3 of 116 negated and 14 of 116 resolved requests from a critical rank (6.9% and 6.0%), and changed no false critical on the general set. Since a missed critical is the worst error, the veto stays an optional module, off in the final engine. How often real ward requests negate an alarm, which decides whether the trade pays, is unknown; the demo records, for every completed critical, whether the nurse found it really critical, so the log of a pilot would show whether negated requests cause enough false criticals to switch it on.

## Demo

The engine runs in a small web application (FastAPI with plain HTML and JavaScript). A replayed ward shift sends scripted requests at a chosen speed. The nurse board orders cards by urgency, then waiting time; each card shows room, bed, the request, a Turkish reason line and badges such as *Kritik*, *Olası kritik* (a critical from a weak guess only, which tops the board without claiming certainty) and *Refakatçi* (companion). Only confident criticals beep. When completing a critical, the nurse answers whether it really was critical. Every event goes to an append-only log protected from edits; in real use, these answers would measure the false-alarm rate on real requests, which synthetic data cannot.

## Discussion

**What worked.** A plain classifier with a readable safety layer caught far more emergencies than a general 8B language model, and kept false criticals near 3% where a published medical model reaches full recall only by calling four of five requests urgent. The task is narrow and well defined, and a model trained on thousands of examples of exactly this task has an advantage over one prompted to do it. The protocol matters less for its numbers than for its form: a nurse can read "vomit + dark vomit → critical", disagree and change it.

**What tone and negation taught us.** Both our first model and Llama 3.1 treated calm wording as a sign of low urgency, a dangerous bias because seriously ill patients are often quiet, and invisible unless tested. Negation is the same kind of blind spot: it was absent from the training data and almost absent from the test sets, so no score showed it until a dedicated set was written. Each targeted test set we added found a weakness the general sets could not. Turkish morphology may be part of the cause [32]; NegEx-style handling in our rules [29], adapted to suffixes inside the verb, and negated training examples halved the errors. The development set promised more than the blind set delivered: a development set by the same writer as the training data flatters, which is the generator-style problem [36] inside our own pipeline.

**Contamination.** The protocol was first written after seeing test errors. Instead of reporting that score, we wrote a new test set blind to the design and reported only that. We think this is the most important methodological choice in the project, and we followed it again for negation, using a Gemini-written development set for fixes and keeping the Claude-written negation set blind. The second general set, written after all tuning, put critical recall about three points below the first fresh set (five with the veto), which had quietly become a development set. With 34 critical slots per set this difference is within chance, but it is the direction contamination predicts, and only the blind number can be reported as the engine's.

**Why not just use a language model?** A larger model with few-shot examples might do much better than our zero-shot 8B baseline [5], [6], which is a weak comparison; we did not test one. But general models also miss emergencies [12], and a ward device that sends patient words to a cloud service raises privacy and availability questions, and Dousery shows a second risk: a medical model's habit of advising and diagnosing is hard to switch off. Our engine runs on an ordinary laptop CPU without network access and cannot say anything it was not written to say.

## Limitations

The grid, labels and data are ours, and the competitors were not built for our grid, so all comparisons are on home ground. No patient wrote any of these texts, and language models share habits: all test sets come from language models and one specification, so a new blind set may resemble the old ones more than real ward messages do, and even our blind numbers may be optimistic. A text's label is the cell its writer was asked to write, and no second person labeled the texts, so every score measures agreement with our own labeling guide, not clinical correctness, and some errors may be label errors: three of the eight missed criticals are judgment calls. No nurse has checked the grid, the labels or the protocol. Each set holds about 100 critical texts from 34 slots, so one text moves critical recall by about one point and the intervals are wide (Section IV-E). Negation is reduced, not solved, and critical recall is below our target. The engine assumes a short written request. Many ward patients cannot or will not type, above all in an emergency, so it is meant to complement the call button, not replace it: in our demo a call without text is not accepted, and on a real ward such a call must keep its ordinary place and never be ranked below sorted requests. Written requests avoid accents but not dialect; patients may use regional words, which our test sets do not cover. Finally, we did not measure what matters most: whether sorting requests changes response times or outcomes on a real ward.

## Future Work

**Critical recall.** The engine reached 92.2% on the second blind set, below our 95% target. The misses point to two places: vague but alarmed requests, where the line between critical and soon needs a nurse's judgement in the labeling guide, and worsening breathlessness. Any change has to be scored on a new blind set again.

**Negation.** The negated requests still ranked critical mostly state the opposite of the alarm instead of negating it. Such requests are rare on a ward, and some are ambiguous there ("uyandı", woke up, can itself be urgent for a patient in a coma), so we stopped before tuning for them.

**Voice.** Understanding weak, elderly or regional speech on a noisy ward is a research project of its own; this paper asks what happens once a request is in words. In a preliminary test, synthetic voices read the test texts and Whisper [48] transcribed them. We do not report its numbers: synthetic speech is much easier to recognize than elderly, weak or accented patients on a real ward, and recognition can drop a negation ("nefes alamıyor", cannot breathe, heard as "nefes alıyor", is breathing), which turns an emergency into a calm request. Voice input needs real recordings before any claim.

**Validation.** A nurse and a second labeler should label 150-200 texts independently, with agreement reported as kappa, before any number here is taken as clinical. Real requests from a real ward and a few-shot or stronger language-model baseline are the next comparisons.

## Conclusion

A small, explainable engine can sort Turkish ward requests and put most emergencies at the top of a nurse's board. On both blind general sets it caught far more criticals than a zero-shot 8B language model, and kept false criticals near 3% where a published Turkish triage model calls four of five requests urgent and adds diagnoses and advice. Blind test sets kept the claims honest. A dedicated negation set showed that negated symptoms were often ranked critical; negated training examples, negation-aware rules and fine-tuned BERTurk brought this from 46.6% to 9.5% on the same blind set, and to 6.9% with an optional veto that costs real criticals. A second general set, written after all tuning, put critical recall at 92.2% (95% interval 86-97%), below our 95% target. The engine is a working baseline with room for improvement, not a finished system; the Future Work section lists the next steps.

## Acknowledgment

All training and test texts were generated by large language models (Gemini and Claude), as described in Section III-B. AI coding assistance was used to build the software. [Adjust to the course's disclosure rules.]

## References

1. J. I. Westbrook, A. Woods, M. I. Rob, W. T. M. Dunsmuir, and R. O. Day, "Association of interruptions with an increased risk and severity of medication administration errors," *Archives of Internal Medicine*, vol. 170, no. 8, pp. 683-690, 2010.
2. S. Sendelbach and M. Funk, "Alarm fatigue: a patient safety concern," *AACN Advanced Critical Care*, vol. 24, no. 4, pp. 378-386, 2013.
3. S. Si, R. Wang, J. Wosik, H. Zhang, D. Dov, G. Wang, R. Henao, and L. Carin, "Students need more attention: BERT-based attention model for small data with application to automatic patient message triage," in *Proc. Machine Learning for Healthcare (MLHC)*, 2020, arXiv:2006.11991.
4. J. Gatto, P. Seegmiller, T. Burdick, P. Resnik, R. Rahat, S. DeLozier, and S. M. Preum, "Medical triage as pairwise ranking: a benchmark for urgency in patient portal messages," arXiv:2601.13178, 2026.
5. L. Zhou and J. Li, "Few-shot large language models for actionable triage categorization of online patient inquiries," arXiv:2605.15680, 2026.
6. V. Moura Junior et al., "Cloud vs. on-premise large language models for urgent patient-portal message screening: a comparative evaluation," *npj Digital Medicine*, 2026, doi: 10.1038/s41746-026-03477-6.
7. N. Ngao, Z. Wang, L. Nderu, T. Mwalili, T. August, and K. Ronen, "Detecting urgency in multilingual medical SMS in Kenya," in *Proc. AACL-IJCNLP 2022 Student Research Workshop*, 2022, pp. 68-75.
8. S. Levin et al., "Machine-learning-based electronic triage more accurately differentiates patients with respect to clinical outcomes compared with the Emergency Severity Index," *Annals of Emergency Medicine*, vol. 71, no. 5, pp. 565-574, 2018.
9. Y. Raita, T. Goto, M. K. Faridi, D. F. M. Brown, C. A. Camargo Jr., and K. Hasegawa, "Emergency department triage prediction of clinical outcomes using machine learning models," *Critical Care*, vol. 23, art. 64, 2019.
10. N. W. Sterling, R. E. Patzer, M. Di, and J. D. Schrager, "Prediction of emergency department patient disposition based on natural language processing of triage notes," *International Journal of Medical Informatics*, vol. 129, pp. 184-188, 2019.
11. L. Masanneck et al., "Triage performance across large language models, ChatGPT, and untrained doctors in emergency medicine: comparative study," *Journal of Medical Internet Research*, vol. 26, art. e53297, 2024.
12. A. Ramaswamy et al., "ChatGPT Health performance in a structured test of triage recommendations," *Nature Medicine*, vol. 32, no. 5, pp. 1671-1675, 2026.
13. D. Fraile Navarro, J. Sheng, F. Magrabi, and E. Coiera, "Evaluation format, not only model capability, shapes measured triage failure in consumer health AI," arXiv:2603.11413, 2026.
14. H. L. Semigran, J. A. Linder, C. Gidengil, and A. Mehrotra, "Evaluation of symptom checkers for self diagnosis and triage: audit study," *BMJ*, vol. 351, art. h3480, 2015.
15. M. L. Schmieding, M. Kopka, K. Schmidt, S. Schulz-Niethammer, F. Balzer, and M. A. Feufel, "Triage accuracy of symptom checker apps: 5-year follow-up evaluation," *Journal of Medical Internet Research*, vol. 24, no. 5, art. e31810, 2022.
16. İ. Sarbay, G. Bozdereli Berikol, and İ. U. Özturan, "Performance of emergency triage prediction of an open access natural language processing based chatbot application (ChatGPT): a preliminary, scenario-based cross-sectional study," *Turkish Journal of Emergency Medicine*, vol. 23, no. 3, pp. 156-161, 2023.
17. S. Paslı, A. S. Şahin, M. F. Beşer, H. Topçuoğlu, M. Yadigaroğlu, and M. İmamoğlu, "Assessing the precision of artificial intelligence in ED triage decisions: insights from a study with ChatGPT," *American Journal of Emergency Medicine*, vol. 78, pp. 170-175, 2024.
18. A. Ş. Akan, S. Kucuk, Ş. Yakar, M. Tutam, H. Esen, and İ. Toker, "Artificial intelligence-driven triage in emergency departments: a comparative study of machine learning approaches," *Revista da Associação Médica Brasileira*, vol. 72, no. 9, 2026.
19. A. Koca, O. Polat, A. B. Oğuz et al., "Reliability and validity of a new computer-based triage decision support tool: ANKUTRIAGE," *Disaster Medicine and Public Health Preparedness*, vol. 17, art. e162, 2023.
20. H. Erdoğan Akbulut, H. Ediz Atmaca, and A. Avcı, "Predicting emergency department triage levels using hyperparameter-optimized gradient boosting models: a retrospective study from Türkiye," *Healthcare*, vol. 14, no. 24, art. 4302, 2026, doi: 10.3390/healthcare14244302.
21. H.-M. Tzeng, "Perspectives of staff nurses of the reasons for and the nature of patient-initiated call lights: an exploratory survey study in four USA hospitals," *BMC Health Services Research*, vol. 10, art. 52, 2010.
22. H.-M. Tzeng, M. G. Titler, D. L. Ronis, and C.-Y. Yin, "The contribution of staff call light response time to fall and injurious fall rates: an exploratory study in four US hospitals using archived hospital data," *BMC Health Services Research*, vol. 12, art. 84, 2012.
23. J. Klemets and P. Toussaint, "Does revealing contextual knowledge of the patient's intention help nurses' handling of nurse calls?" *International Journal of Medical Informatics*, vol. 86, pp. 1-9, 2016.
24. A. Özkan and A. Hiçerimez, "Kadın doğum hastanesi hemşire çağrı zili kullanımı ile hasta memnuniyeti ve düşen hasta sayısı arasındaki ilişki," *Sağlık Akademisyenleri Dergisi*, vol. 10, no. 2, pp. 207-214, 2023.
25. F. Ongenae et al., "An ontology-based nurse call management system (oNCS) with probabilistic priority assessment," *BMC Health Services Research*, vol. 11, art. 26, 2011.
26. K. K. Sayyad Liyakat, "AI-based nurse call & patient assistance system," *Recent Trends in Information Technology and its Application*, vol. 10, no. 1, pp. 10-21, 2026, doi: 10.5281/zenodo.24490138.
27. M. R. Arbabshirani et al., "Advanced machine learning in action: identification of intracranial hemorrhage on computed tomography scans of the head with clinical workflow integration," *npj Digital Medicine*, vol. 1, art. 9, 2018.
28. T. J. O'Neill et al., "Active reprioritization of the reading worklist using artificial intelligence has a beneficial effect on the turnaround time for interpretation of head CT with intracranial hemorrhage," *Radiology: Artificial Intelligence*, vol. 3, no. 2, art. e200024, 2021.
29. W. W. Chapman, W. Bridewell, P. Hanbury, G. F. Cooper, and B. G. Buchanan, "A simple algorithm for identifying negated findings and diseases in discharge summaries," *Journal of Biomedical Informatics*, vol. 34, no. 5, pp. 301-310, 2001.
30. H. Harkema, J. N. Dowling, T. Thornblade, and W. W. Chapman, "ConText: an algorithm for determining negation, experiencer, and temporal status from clinical reports," *Journal of Biomedical Informatics*, vol. 42, no. 5, pp. 839-851, 2009.
31. T. H. Truong, T. Baldwin, K. Verspoor, and T. Cohn, "Language models are not naysayers: an analysis of language models on negation benchmarks," in *Proc. 12th Joint Conf. Lexical and Computational Semantics (\*SEM)*, 2023, pp. 101-114.
32. A. B. Güven, A. Rogers, L. Weissweiler, J. Nivre, and R. van der Goot, "BLiMPPI: benchmark of linguistic minimal pairs for polarity items," arXiv:2610.13607, 2026.
33. M. Gardner et al., "Evaluating models' local decision boundaries via contrast sets," in *Findings of the Association for Computational Linguistics: EMNLP 2020*, 2020, pp. 1307-1323.
34. M. T. Ribeiro, T. Wu, C. Guestrin, and S. Singh, "Beyond accuracy: behavioral testing of NLP models with CheckList," in *Proc. 58th Annu. Meeting of the Association for Computational Linguistics*, 2020, pp. 4902-4912.
35. R. Geirhos, J.-H. Jacobsen, C. Michaelis, R. Zemel, W. Brendel, M. Bethge, and F. A. Wichmann, "Shortcut learning in deep neural networks," *Nature Machine Intelligence*, 2020, doi: 10.1038/s42256-020-00257-z.
36. M. Sun, Y. Yin, Z. Xu, J. Z. Kolter, and Z. Liu, "Idiosyncrasies in large language models," in *Proc. 42nd Int. Conf. Machine Learning (ICML)*, 2025, arXiv:2502.12150.
37. M. S. Baysan and T. Güngör, "TR-MTEB: a comprehensive benchmark and embedding model suite for Turkish sentence representations," in *Findings of the Association for Computational Linguistics: EMNLP 2025*, Suzhou, China, Nov. 2025, pp. 8867-8887.
38. O. Arslan et al., "TR-TEB: Turkish text embedding benchmark," in *Proc. 15th Language Resources and Evaluation Conf. (LREC)*, 2026, pp. 11028-11044.
39. S. Schweter, "BERTurk: BERT models for Turkish," Zenodo, 2020, doi: 10.5281/zenodo.3770924.
40. İ. Ü. Oğul, F. Soygazi, and B. Ergenç Bostanoğlu, "TurkMedNLI: a Turkish medical natural language inference dataset through large language model based translation," *PeerJ Computer Science*, vol. 11, art. cs-2662, 2025.
41. M. A. Bayram, B. Diri, and S. Yıldırım, "Healthcare-focused Turkish medical LLM: training on real patient-doctor question-answer data for enhanced medical insight," *ACM Transactions on Asian and Low-Resource Language Information Processing*, vol. 24, no. 11, pp. 1-13, 2025.
42. D. Yarar, "Turkish medical emergency triage dataset," Kaggle, 2025. [Online]. Available: https://www.kaggle.com/datasets/doguseryarar/turkish-medical-emergency-triage-dataset
43. D. Yarar, "turkish-medical-triage-llama3-gguf," Hugging Face model card, 2024. [Online]. Available: https://huggingface.co/dousery/turkish-medical-triage-llama3-gguf
44. A. Grattafiori et al., "The Llama 3 herd of models," arXiv:2407.21783, 2024.
45. L. Wang, N. Yang, X. Huang, L. Yang, R. Majumder, and F. Wei, "Multilingual E5 text embeddings: a technical report," arXiv:2402.05672, 2024.
46. J. Chen, S. Xiao, P. Zhang, K. Luo, D. Lian, and Z. Liu, "BGE M3-Embedding: multi-lingual, multi-functionality, multi-granularity text embeddings through self-knowledge distillation," arXiv:2402.03216, 2024.
47. Zemberek-NLP, "NLP tools for Turkish," GitHub repository; Python port: zemberek-python (Loodos). [Online]. Available: https://github.com/ahmetaa/zemberek-nlp
48. A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey, and I. Sutskever, "Robust speech recognition via large-scale weak supervision," in *Proc. 40th Int. Conf. Machine Learning (ICML)*, 2023, pp. 28492-28518.
