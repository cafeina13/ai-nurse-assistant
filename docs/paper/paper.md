title: Sorting, Not Deciding: A Proof-of-Concept Turkish Triage Engine for Ward Requests on Synthetic Data
authors: [Author Name]
header: AI IN HEALTHCARE, COURSE PROJECT, 2026
abstract: A ward call button tells the nurse that someone needs them, but not why. We present a proof of concept that reads a short Turkish request typed at the bedside and sorts it into one of 28 cells (category × urgency), so that a nurse board can show likely emergencies first. The engine orders and flags; it never diagnoses, advises or questions the patient. It combines fine-tuned BERTurk, a readable protocol, safety rules and a veto for negated symptoms. We found no public dataset of real Turkish patient requests with urgency labels, so all texts are synthetic and labeled by our own guide, which no nurse has validated. On two blind test sets written after all tuning, the engine ranked 90.2% (95% interval 82-96%) and 88.2% (83-93%) of critical requests critical, below our 95% target, with about 3% false criticals. Two 8-billion-parameter language models given 38 worked examples reached 79-89% with 12-14% false criticals, using 73 times as many parameters. On a blind negation set the engine ranked 6.9% of negated symptoms critical (12.5% where the affirmed symptom is critical), against 46.6% for our first engine before any negation work. Its gain over that simpler first engine is in negation, not in recall. These numbers measure agreement with our labeling guide on synthetic text, not clinical performance; real ward requests are the necessary next step.
index_terms: Clinical decision support, negation, nurse call system, synthetic data, text classification, triage, Turkish natural language processing.
---

## Introduction

On a hospital ward, a patient who needs something presses a call button. A light comes on at the nurse station, and a nurse walks to the room to find out what is wrong. The call carries no content: a request for water and a patient who cannot breathe look the same until someone arrives. When several calls come at once, the order in which they are answered depends on who is free and which light they see first.

If the request carried a few words ("nefes alamıyorum", I cannot breathe; "su alabilir miyim", may I have water), the calls could be sorted before anyone walks. This is the task of this work: a **triage engine** that reads a short Turkish request and places it in a grid of categories and urgency levels, so that a nurse board shows emergencies first and gives the nurse a reason for each position.

Two design principles shaped the engine. First, *sort, never decide*: the engine orders and flags; it does not diagnose, does not advise patients and does not replace the nurse's judgement. Second, *never question the patient*: asking follow-up questions is the nurse's job, and we assume that an automated dialogue would slow a patient down at the worst moment. This is a design choice, not a finding. A third principle governs alarms: *order generously, interrupt carefully*. Interruptions harm nursing work; each interruption during medication administration was associated with about a 12.7% increase in clinical errors [1]. Alarms that ring too often stop being heard: 72-99% of clinical alarms are false, and alarm fatigue has been linked to patient deaths [2]. So every likely critical request goes to the top of the board, but only confident ones make a sound.

The main metric is **critical recall**, the share of truly critical requests the engine ranks critical. A missed critical is the worst error; a false critical costs a walk. False criticals still matter, because a board where everything is red sorts nothing.

Our contributions are: (1) a grid of 12 request categories and 28 category-urgency cells for a Turkish internal medicine ward, with labeling rules for hard cases; (2) synthetic Turkish data, including a *tone bank* that breaks the shortcut "panicky wording means critical", a *fresh* test set written blind to our design, a blind *negation* test set and a negation training bank; (3) a hybrid engine of classifier, safety rules and a readable protocol, where every decision shows which layers led to it; (4) a head-to-head comparison on the same texts with zero-shot and few-shot 8B language models, one of them trained on Turkish, and with a published Turkish medical triage model as a reference; (5) a negation study with blind contrast-group test sets, negated training examples, negation-aware rules and a veto by fine-tuned BERTurk confirmed by a learned status model, with Turkish morphological analysis tested as model input; and (6) a working demo with a replayed ward shift.

## Related Work

**Triage of patient-written messages.** Si et al. [3] classified 1,756 English portal messages into three urgency levels; only about 10% were urgent, so they reported macro-F1 rather than accuracy. PMR-Bench [4] frames message triage as pairwise ranking (which of two messages is more urgent), with 20,101 pairs labeled from clinicians' responses, some with real health-record data. Zhou and Li [5] sorted real English online health inquiries into four action classes and compared TF-IDF and BioBERT baselines with six prompted language models at 0, 4 and 12 shots. Claude Haiku 4.5 with 12 shots had the best macro-F1 (0.475, against 0.378 for BioBERT), Llama 3.1 8B with 12 shots came second (0.464), GPT-4o-mini with 12 shots had the best urgent-or-higher recall (0.984), and the urgent class stayed the hardest for every model. Moura Junior et al. [6] compared six language models on real portal messages; four, one of them small enough to run on site, reached an urgent sensitivity of at least 0.97, while specificity stayed limited. Ngao et al. [7] detected urgency in multilingual text messages from pregnant and postpartum women in Kenya to help nurses respond; their best models did not reach the threshold for clinical usefulness they had set. All of these works concern messages that can wait hours, not a ward where a request may need an answer within minutes, and none is in Turkish.

**Emergency triage and language models.** Machine learning on emergency department records predicts critical outcomes better than the Emergency Severity Index (ESI) [8], [9], and the nurse's free-text triage note alone carries signal: a bag-of-words model reached an AUC of 0.737 and paragraph vectors 0.785 [10], the same sparse-versus-dense comparison we make. These systems read clinician notes and vital signs, not a patient's own words. Language models used for triage err at the extremes. In one study they over-triaged while untrained doctors under-triaged [11]; in another, a consumer health chatbot under-triaged 52% of emergencies, and family members playing symptoms down shifted its answers in edge cases (odds ratio 11.7) [12], although a later analysis argues that such rates depend heavily on the test format [13]. Online symptom checkers, the older kind of triage engine, gave appropriate triage advice in 57% of cases in 2015 [14] and in about 56% five years later, missing more than 40% of emergencies [15].

**Triage in Turkey.** Turkish studies of triage AI start from structured emergency department data. ChatGPT assigned ESI levels to 50 written scenarios with fair agreement (κ = 0.341) but did well on the most urgent cases (κ = 0.707) [16]. GPT-4, given local triage rules and patient data typed in by a physician, agreed with the reference as well as the triage team did (κ = 0.899 vs 0.893) [17]. Classical classifiers on vital signs and a chief complaint reached about 0.90 accuracy on 510 records [18], and ANKUTRIAGE is a validated rule-based tool in which the nurse picks the complaint from a list [19]. The closest text work predicted triage levels for 116,814 visits from vital signs and free-text chief complaints recorded by triage nurses; its best macro-F1 was 0.543, and a Turkish biomedical BERT gave no advantage [20]. None of these reads text written by the patient.

**Ward requests and nurse calls.** Tzeng [21] surveyed 808 nursing staff on why patients use call lights; bathroom help, pain medication and IV or pump problems lead the list, and we used this ranking to weight topics in our synthetic data. Faster call light response is associated with fewer falls [22], and nurses find it stressful not to know why a patient is calling when they must choose between patients; a short reason helps, but not too much information [23]. In a Turkish maternity hospital, 36,501 call-bell records showed that more calls and slower responses went with lower patient satisfaction [24]. Ongenae et al. [25] gave nurse calls a priority from the patient's risk profile. Sayyad Liyakat [26] describes a bedside voice system that maps spoken requests in Hindi, English and Marathi to six intents and three priority levels, with self-reported accuracy from 10 beds; we cite it as the closest system in kind, not as evidence. To our knowledge no evaluated system sorts Turkish ward requests.

**Sorting without deciding.** An algorithm that moved likely intracranial hemorrhage up a radiology worklist cut the median time to diagnosis from 512 to 19 minutes [27], and a later study found that reordering the worklist shortened waits while flags alone did not [28]. Our engine follows the same pattern for ward requests: it changes the order, not the decision.

**Negation and shortcuts.** In English clinical text, negation is usually found with trigger rules such as NegEx [29]; ConText [30] adds whether a finding is historical or hypothetical, which is what our *resolved* variant tests. Language models remain weak on negation [31]. Turkish adds a morphological problem: negation is a suffix inside the verb, and the authors of a recent multilingual benchmark hypothesize, from how tokenizers segment it, that models do not tell the negation suffix -mA apart from a nominalizer of the same form [32]. Our tone and negation sets are contrast sets [33] and behavioral tests [34]: small edits that should, or should not, change the label. The failures they reveal are shortcut learning [35]. Finally, a classifier can tell which language model wrote a text with 97.1% accuracy [36], so a test set written by the same generator as the training data can reward its style; our test sets were therefore written by other models.

**Turkish language resources.** We chose embedding models from the Turkish benchmark TR-MTEB [37] (a second benchmark, TR-TEB [38], also covers Turkish) and fine-tuned BERTurk [39]. Turkish medical NLP has an inference set translated from English with language models [40] and advice models trained on real patient-doctor exchanges [41], but neither labels urgency. We found no public dataset of real Turkish patient requests with urgency labels. The closest resource is a Kaggle set of Turkish emergency complaints with urgency levels 1-5 and model-written responses [42], which describes itself as realistic rather than real and covers neither request categories nor non-clinical needs. Its author also published Dousery [43], a Llama 3 based Turkish triage model with no published evaluation; we run it as a reference point, and the open general models Llama 3.1 8B Instruct [44] and a Turkish Llama 8B as competitors.

## Methods

### The Request Grid

A request is labeled with one *cell*: a category and an urgency level (critical, soon or routine). The 12 categories are breathing, pain, neuro (consciousness), other symptom, fall or injury, physical help, comfort and supplies, medication, equipment, information, emotional, and unclear. Not every category has every urgency (a request for supplies is never critical), which gives 28 cells. Each cell has a one-line meaning, for example *breathing/critical: cannot breathe, or breathlessness getting rapidly worse*, and example topics. The appendix lists all 28 (Table XII).

Hard-case rules keep labels consistent: label the current state, not the topic (pain that has passed is routine); vague distress with no stated need is at least *soon*; with several needs, the most urgent decides; a relative speaking for the patient is labeled like the patient; a routine toilet request from a patient who cannot walk alone becomes *soon*. The grid was written by the author and has not been validated by a nurse.

### Data

All texts are synthetic, generated by large language models from a slot specification: a cell, a topic, a speaker (patient or companion), a register, a spelling style (with and without Turkish letters, typos, chat spelling such as "alamiyom") and a patient context. Table I lists the sets. Training and test texts come from different model families, so a classifier cannot score well by learning one generator's style.

Table: Text Sets and Their Status for the Final Engine
| Set | Texts | Written by | Status |
|---|---:|---|---|
| Training | 5,600 | Gemini | train; 20% is dev |
| Tone bank | 956 | Gemini | train |
| Negation bank | 1,146 | Gemini | train |
| Negation dev | 381 | Gemini | development |
| Claude test | 560 | Claude | development |
| Tone test | 54 | Claude | development |
| Fresh test 1 | 420 | Claude | blind once, then development |
| Negation test 1 | 348 | Claude Opus, Sonnet | blind once, then development |
| **Fresh test 2** | 420 | Claude Sonnet, Haiku | **blind** |
| **Negation test 2** | 348 | Claude Sonnet, Haiku | **blind** |
| **Fresh test 3** | 624 | Claude Sonnet, Haiku | **blind**, 3× criticals |
| Boundary bank | 320 + 80 | Gemini | after the fact only |
Note: Blind: scored with settings fixed in advance, on texts whose writers saw neither our rules nor our errors. A set whose errors we had studied counts as development from then on. Only the three sets in bold give blind numbers for the final engine.

Three sets exist because of problems found along the way. The first model learned that panicky wording means critical: a calm "annemin dudakları morardı" (my mother's lips turned blue) was easy to miss, while an excited "ACİL battaniye lazım!" (URGENT, I need a blanket!) was flagged critical. The *tone bank* adds calm emergencies and panicky trivia, so tone and urgency are no longer correlated. The protocol (Section III-C) was first drafted after we had seen which Claude-test criticals every model missed, which made its score there optimistic. A separate model instance, which never saw our rules, protocol, errors or test texts, therefore wrote the *fresh* set: one calm, one neutral and one urgent text per slot. Finally, the *negation* set contains 116 contrast groups over 29 symptom topics. Each group has the same request three ways: affirmed (the problem is happening), negated (it is not) and resolved (it is over). Two different Claude models each wrote half from the grid and a slot list alone. For training and for checking fixes, Gemini wrote the same kind of contrast groups as a negation bank and a separate development set. After the first round of negation work, two more sets were written the same way, by Claude Sonnet and Claude Haiku: a second negation set with new slots, and a second general set (*fresh 2*) whose specification left out the topic examples that steer the training generator. From then on the first negation set served as a development set, and the two new sets were scored once, with settings fixed in advance. Last, four fresh agents (two Sonnet, two Haiku) wrote a third general set (*fresh 3*) from the same specification with three times as many critical slots, to narrow the recall interval; it was committed before any engine saw it.

One limit on the word *blind* must be stated. The rules, the protocol and much of the code were written with the help of an AI coding assistant, Claude, and Claude models also wrote every test set. The writers were separate instances that received only a specification, but models of one family share phrasing habits, and this may favour our rules.

### The Engine

The engine runs in layers (Fig. 1). Text is first folded (lower case, Turkish letters to ASCII), so "nefes alamıyorum" and "nefes alamiyom" meet. (1) A pressed category button (for example "Ağrı", pain) gives the category directly. (2) A classifier predicts the cell with a confidence. (3) A *protocol*, a readable table of 59 facts (word patterns such as *vomit*, *dark vomit*, *breath*) and 47 ordered lines such as "vomit + (blood or dark vomit) → fall_injury/critical", acts as a safety net: in the chosen *hybrid critical* mode the classifier decides the cell, but a protocol critical line overrides a non-critical answer. (4) 51 safety rules on red-flag phrases ("nefes alamıyorum", "bayıldı", "kan kusuyor") force critical; rules only raise urgency, and only the veto (6) can lower them. Rules and protocol facts skip a match that is negated, by a suffix right after the stem ("bayıl-ma-dı", "morar-mı-yor") or by a word right after the phrase ("ağrı yok", "geçti"); phrases that are negative themselves ("nefes alamıyorum") are exempt. Breathing, pain and neuro rules also stop when the message says the problem has passed, while falls, bleeding and self-harm stay critical. (5) Flags mark *uncertain* cases and decide which criticals *interrupt*: a critical rings only when the classifier or the protocol calls it critical and a safety rule agrees, or when the classifier alone is at least 0.9 confident; any other critical tops the board without a sound. (6) A *negation veto*, a separable module that is on in the final engine: fine-tuned BERTurk, as the classifier inside the hybrid, may lower a critical from any layer to soon when it gives all critical cells together less than a threshold (0.3, or 0.5 in setting B below) and a separate *status model* reads the problem as absent or over with a probability of at least 0.5. The status model is TF-IDF trained on the affirmed, negated and resolved labels of the negation bank, so no word list decides. A vetoed card is flagged for the nurse and never rings; self-harm is never lowered, and falls and bleeding only when the status model reads them as not having happened rather than as over. (7) Patient context applies last, such as the toilet rule above.

Figure: pipeline.png | The engine's layers in the order they run, and the reasons they give for one request; a rule shows the word stem it matched. Orange layers can only raise a request to critical; the dashed layer, part of the final engine only, can lower one.

Every decision carries its reasons, shown on the board in Turkish: "kural: nefes alamı" (rule: the word stem it matched), "model %91", "protokol: kusma + koyu kusmuk" (protocol: vomiting + dark vomit). These name the layers and the matched facts; a confidence is not an explanation, and whether nurses find the reasons useful is untested.

We compared classifiers: TF-IDF (character 2-5-grams and word 1-2-grams, logistic regression); frozen sentence embeddings (multilingual-e5 base and large [45], bge-m3 [46] and turkish-embedding-model, chosen from TR-MTEB) with logistic regression; fine-tuned BERTurk (cased, uncased and 128k vocabulary; 4 epochs, learning rate 3·10⁻⁵, settings fixed before any run); and soft-voting ensembles that average cell probabilities. We also tested Turkish morphological analysis as model input: Zemberek [47], through its Python port, normalizes informal spelling ("daralmiyo" → "daralmıyor") and tags every word, telling negation ("daral-ma", *neg*) from inability ("al-ama", *unable*); the tags are added to the text so the classifier learns from words and grammar together. The final engine's settings were chosen on sets that counted as development at that time (Table I). Table II maps the names used in this paper to what they run. Models are dbmdz/bert-base-turkish-uncased and dbmdz/bert-base-turkish-128k-cased; prompts, specifications, code and every run's record are in the project repository [Repository link].

Table: Engine Names Used in This Paper
| Name | Classifier | Negation work | Veto | Param. | CPU time |
|---|---|---|---:|---:|---:|
| First engine, before negation work | TF-IDF | none | off | 0.7M | 5 ms |
| Demo engine | TF-IDF | rules only | off | 0.7M | 5 ms |
| **First engine** (hybrid, TF-IDF) | TF-IDF | bank, rules | off | 0.7M | 5 ms |
| **Final engine** (setting A) | BERTurk uncased | bank, rules | 0.3 | 111M | 120 ms |
| Setting B | BERTurk uncased + 128k | bank, rules | 0.5 | 296M | n/m |
Note: All use the same protocol (hybrid "critical"), the 51 safety rules and the tone bank. Negation work: the negation training bank, and rules and facts that skip negated matches. Setting B's 128k model also reads morphological tags. Time: median per request, one at a time, on a laptop CPU (Intel i7-12650H), measured for the first and the final engine; the other TF-IDF rows have the same structure. n/m: not measured.

### Competitors

All competitors ran on Kaggle on exactly the same texts. None was built for our 28-cell grid. Dousery [43], a Llama 3 based Turkish triage model in 4-bit GGUF form, received the raw request with the system prompt from its model card and answers with a level and advice ("ACİL: ..."). Its levels do not match ours, so we mapped them two ways: ACİL as critical and ACİL as soon. It is a diagnostic and advisory model for the emergency room, not a board sorter, so its scores only check whether such a model could be used as it is; they are not a contest. Llama 3.1 8B Instruct [44] (4-bit GGUF, temperature 0) ran zero-shot with a system prompt that holds what a human labeler gets: every cell's meaning, example topics and the hard-case rules; it answers in JSON. After a review called zero-shot an easy opponent, we added few-shot runs at 8B, the smallest common size of open instruction-tuned models. The few-shot models are Llama 3.1 8B and Turkish-Llama-8b-Instruct [48], a Llama 3 8B further trained on Turkish (its authors' 4-bit file), each with the same prompt plus 38 worked examples as earlier chat turns, and the Turkish model also zero-shot. The examples come only from our Gemini-written training banks, by a rule fixed before any run: one per cell, four calm criticals and three negated and three resolved texts from contrast groups whose affirmed text is critical. These runs came after all our engines were frozen and covered both general sets and the second negation set. Each model got one prompt, one set of examples, 4-bit weights and temperature 0, with no tuning, while our engine went through many variants; better prompts might narrow the gaps. Every answer of the language models was usable JSON with a valid urgency. All engines are scored on urgency (critical, soon, routine), the one scale all of them produce.

### Metrics

Critical recall comes first. Table III defines every metric with its denominator. The three tones of a slot, or the three variants of a contrast group, are not independent, so 95% intervals come from a bootstrap that resamples whole slots or groups (10,000 draws). The first two general test sets hold only 34 critical slots each, so one slot is about 3 points of recall although one text is about 1; the third holds 102.

Table: Metrics (Shares of Texts)
| Metric | Counted | Out of |
|---|---|---|
| Critical recall | ranked critical | truly critical |
| False criticals | ranked critical | truly soon or routine |
| Under-triage | ranked below the true urgency | all |
| Urgency accuracy | urgency right | all |
| Cell accuracy | category and urgency right | all |
| Ringing | critical, with a sound | truly critical |
| False interrupts | critical, with a sound | truly soon or routine |
| Negated → critical | ranked critical | negated, labeled non-critical |
| Resolved → critical | ranked critical | resolved, labeled non-critical |
| Inversions | twin ranked above its affirmed request | contrast groups |

Before testing we set targets: on the general sets, critical recall of at least 95%, at most 5% false criticals and no false interrupts; on the negation sets, at most 5% of negated and at most 5% of resolved requests ranked critical, and at most 2% inversions. They are our own working goals, not clinical standards, and in hindsight no false interrupts at all was unrealistic.

## Results

### Building the Engine

Table IV shows the development history. Rules alone catch about half the criticals: people describe emergencies in more ways than a phrase list can hold. The protocol alone is weaker than the classifier, and letting it decide everything hurts (82.0%); used as a net for criticals only, it adds about two points. The "raise" mode ties on recall but changes more cells, so "critical" was chosen. Frozen embeddings tied TF-IDF (94.8% vs 94.1%), but missed different texts: of about 40 missed criticals on the Claude test, only 6 were shared.

Table: Development Set (n = 1,120)
| Step | Crit. recall | False crit. | Cell acc. |
|---|---:|---:|---:|
| Safety rules alone | 54.8% | 2.6% | n/a |
| TF-IDF + rules | 94.5% | 3.8% | 88.1% |
| + tone bank | 94.1% | 5.5% | 86.7% |
| Protocol alone | 73.9% | 5.5% | 68.5% |
| Hybrid "raise" | 96.0% | 7.4% | 82.3% |
| **Hybrid "critical"** | **96.0%** | 7.4% | **85.6%** |
| Hybrid "protocol" | 82.0% | 5.7% | 74.4% |
Note: n/a: rules only name critical cells. The first row was recomputed with the final rule set.

### The Tone Shortcut

Without the tone bank, the classifier alone caught only 64.3% of the 28 calm criticals in the tone test, and 26.9% of the 26 panicky non-criticals were flagged critical. With the tone bank, calm criticals rose to 89.3% (100% for the TF-IDF hybrid, interval 88-100%) and panicky false criticals fell to 0% (0-13%). These samples are small and show a direction, not a rate. The price was more false criticals on the Claude test (5.7% to 8.5%).

### Head-to-Head Comparison

On the fresh set the hybrid raised critical recall from 89.2% (TF-IDF and rules) to 96.1% for about one point more false criticals, with no false interrupts. These texts were new at the time, so the protocol was more than a patch for known errors; Section IV-F repeats the comparison on the later sets. This set then guided further work, so for the final engine it counts as development. Table V compares the first engine, after the negation fix of Section IV-E, with the competitors.

Table: Fresh Test 1 (n = 420); First Engine after the Negation Fix
| Engine | Crit. recall | False crit. | Urg. acc. | Cell acc. |
|---|---:|---:|---:|---:|
| **Ours, first engine** | **96.1%** | 3.8% | **90.5%** | **87.1%** |
| Llama 3.1 8B, zero-shot | 61.8% | 3.1% | 73.1% | 58.3% |
| Llama 3.1 8B, few-shot | 90.2% | 12.3% | 82.6% | 73.8% |
| Turkish Llama 8B, zero-shot | 36.3% | 1.3% | 72.6% | 53.1% |
| Turkish Llama 8B, few-shot | 89.2% | 12.6% | 80.5% | 69.3% |
| Dousery, ACİL = crit. | 100% | 74.8% | 42.1% | n/a |
| Dousery, ACİL = soon | 2.9% | 0% | 50.7% | n/a |
Note: n/a: Dousery names no category, so it has no cell accuracy.

Llama 3.1 is cautious but misses many emergencies, most often the calm ones: critical recall 52.9% on calm texts, 58.8% neutral and 73.5% urgent, against 94.1%, 94.1% and 100% for our engine. This is the tone shortcut again, in a model we did not train; Ramaswamy et al. found the mirror image in a commercial chatbot, which grew less urgent when family members played symptoms down [12]. Dousery does not sort: it called 337 of 420 requests ACİL, 78 NORMAL and 3 ÇOK ACİL. It also writes diagnoses and tells patients to call 112 (on an earlier 614-text run, a diagnosis in 298 answers and 112 in 393), which breaks the first design principle for a patient-facing device.

Worked examples change the language models more than the instructions do. With 38 examples, Llama 3.1 caught 90.2% of criticals and the Turkish model 89.2%, close to our first engine's 96.1% (the Llama interval, 83.3-96.1%, nearly reaches it), and both lost most of their calm-wording bias (85.3% and 88.2% on calm criticals). The price is false criticals: 12.3% and 12.6% of non-critical requests, against 3.8% for our engine, so a board would show about one wrong emergency in eight. Training on Turkish did not help without examples: the Turkish model zero-shot caught only 36.3%, fewer than Llama 3.1.

### BERTurk and Ensembles

Table VI compares stronger classifiers with the same splits, rules on top in every row, before the negation work. The hybrid over a three-model ensemble (TF-IDF, turkish-embedding-model and bge-m3) was the best engine at this stage: it keeps the demo engine's critical recall, nearly halves false criticals and under-triage, and gets six more points of cells right. It was also best on the development set (96.7% vs 96.0%), a margin of about two texts. BERTurk alone gets more cells right than TF-IDF with fewer false criticals but catches no more criticals. The ensemble needs torch and about 2.5 GB of models, so the demo still runs the TF-IDF hybrid; the negation work (Section IV-E) later favored BERTurk.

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

The fresh set holds about 6 negated or "it is better now" texts in 420, none critical, so the scores above say little about negation. The blind negation set measures it directly (Table VII). Before any fix, all engines caught 89-97% of the affirmed criticals, but every engine with safety rules also ranked 34-47% of the negated requests critical, and many of these would ring; even BERTurk alone ranked 20.7% critical. Turkish marks negation inside the verb ("bayıl-ma-dı", did not faint), and the critical phrase "nefes ala-mı-yor" (cannot breathe) is itself negative, so to n-grams a negation suffix can look like a sign of emergency. The rules made it worse: matching "bayıl" inside "bayılmadı", they alone flagged about 27% of negated texts.

We made three changes, checked only on the Gemini development set: training on the negation bank, negation-aware rules (Section III-C) and the same check for protocol facts. On the development set every engine then ranked at most 5% of negated texts critical. On the blind set the gains were real but smaller (Table VII). The bank and the development set were written by the same model, and TF-IDF in particular had learned Gemini's phrasings of negation rather than negation itself (3.9% on the development set, 24.1% blind). Fine-tuned BERTurk generalized across writers: alone, it ranked 4.3% of negated and 2.8% of resolved requests critical, within our 5% targets, and it already read negation better than TF-IDF before the bank (20.7% vs 37.9%). Negation was missing from the training data, not beyond the model.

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

**Second round: a veto and a second blind set.** The remaining tension suggested letting BERTurk's reading of negation count without giving up the safety layers. With the veto (Section III-C), the development sets showed negated criticals falling from 10.3% to 6.0% and resolved from 16.7% to 6.5% without losing a critical. Without the status model, the veto cost recall, most on calm criticals (96.4% → 82.1%). Morphological tags did not lower negated criticals: the errors left are mostly requests that state the opposite of the alarm ("cevap veriyor, uyanık", he answers, he is awake) rather than negate it, so there is no negation to tag. They did help BERTurk 128k catch more criticals. We stopped there and froze two settings before any blind scoring. Setting A puts BERTurk uncased in the hybrid with the veto; setting B averages BERTurk uncased and BERTurk 128k with morphology. Each was scored once on the two new blind sets (Table VIII). Both were frozen with the veto on, and we report them as frozen; the rows without the veto show what the module costs and gives.

Table: Second Blind Sets (Fresh Test 2 and Negation Test 2)
| Engine | Crit. recall | False crit. | False interr. | Neg. → crit. | Res. → crit. |
|---|---:|---:|---:|---:|---:|
| *Frozen before scoring* | | | | | |
| **Final engine (A)** | **90.2%** | 3.1% | 1.3% | **6.9%** | 6.0% |
| B | 90.2% | 3.1% | 0.9% | 6.9% | 5.2% |
| *The same engines with the veto switched off* | | | | | |
| A, veto off | 92.2% | 3.1% | 1.3% | 9.5% | 18.1% |
| B, veto off | 92.2% | 3.1% | 0.9% | 11.2% | 17.2% |
| *Older engines, scored afterwards* | | | | | |
| First engine | 91.2% | 3.8% | 0.9% | 29.3% | 18.1% |
| First engine, before negation work | 93.1% | 3.5% | 0.9% | 46.6% | 35.3% |
| Hybrid, ensemble | 91.2% | 3.1% | 0.9% | 17.2% | 17.2% |
| *Competitors* | | | | | |
| Llama 3.1 8B, zero-shot | 59.8% | 5.7% | n/a | – | – |
| Llama 3.1 8B, few-shot | 89.2% | 13.5% | n/a | 6.0% | 0.9% |
| Turkish Llama 8B, zero-shot | 33.3% | 2.2% | n/a | 3.4% | 0.0% |
| Turkish Llama 8B, few-shot | 85.3% | 13.8% | n/a | 6.0% | 1.7% |
| Dousery, ACİL = crit. | 100% | 78.6% | n/a | – | – |
| Dousery, ACİL = soon | 5.9% | 0.6% | n/a | – | – |
Note: The first three number columns are from Fresh test 2, the last two from Negation test 2. n/a: competitors have no rule for when to ring. –: not run on the negation set. The few-shot and Turkish runs were added after our engines had been scored. Nothing was tuned on these sets.

Neither 5% target for negation was met, and since both intervals include 5%, the sets cannot settle it: the final engine ranks 6.9% of negated (95% interval 2.6-12.1%) and 6.0% of resolved requests critical (1.7-10.3%), where the first engine ranks 46.6% and 35.3% before the negation work and 29.3% and 18.1% after it, with no inverted negated twins (0.9% of resolved ones) and 95.3% recall on the affirmed criticals. All eight failures fall in the 64 groups whose affirmed request is critical, the groups that matter most; there the rate is 12.5% (4.7-20.3%).

Critical recall on the new general set did not reach our target: 90.2% (95% interval 82.3-96.1%), with 4.0% under-triage. The same engine had caught 95.1% on the first fresh set, which had guided more than thirteen variants. The interval of the difference runs from -3.9 to +13.7 points, so the drop may be chance; the new set also had other writers and a specification without topic examples, so it may simply be harder. We report 90.2% as the number for an unseen set. All our engines in Table VIII caught 90-93% of these criticals, within about three texts of each other, so the final engine's gain over the first engine is in negation, not recall. The competitors repeated their pattern from the first set: zero-shot Llama 3.1 caught 59.8% of criticals and only 41.2% of the calm ones, and Dousery called 344 of 420 requests ACİL and mentioned 112 in 255 answers. The few-shot models again came close on recall (Llama 3.1 89.2%, interval 82.3-95.1%; Turkish model 85.3%) with 13.5-13.8% false criticals against 3.1% (interval 1.3-5.7%), intervals that do not overlap. On negation they did as well as our final engine or better: 6.0% of negated and 0.9-1.7% of resolved requests ranked critical. But they missed more of the affirmed criticals in the same groups (82.8% and 81.2%, against 95.3%), so part of that caution is the same caution that misses real emergencies. Of the ten criticals the final engine missed, four are vague but alarmed requests ("Babam çok kötü görünüyor", my father looks very bad), a cell both writers flagged as a judgment call; two are worsening breathlessness, and the others are bleeding from stitches, a sudden worst-ever headache, a faint the patient has partly come out of, and sudden disorientation.

Of all 102 criticals, 67.6% would ring, 22.5% would top the board without a sound, and 9.8% were missed. A silent critical was either raised by a rule alone, or called critical by the classifier or the protocol with less than 0.9 confidence and no rule matching. On the development set this cutoff rings 72.8% of criticals for 2.0% false interrupts; 0.8 would ring 80.9% for 2.1%, and 0.7 would ring 84.9% for 2.7%. The cutoff was fixed before these tests, so every blind score here uses 0.9; a pilot could move it on development data.

The veto has a cost. It lowered two of the 102 real criticals, one because "değil" in "BABAM İYİ DEĞİL" (my father is NOT well) read as negation; without it, recall would have been 92.2%. In return it spared 3 of 116 negated and 14 of 116 resolved requests from a critical rank, and changed no false critical on the general set. By our own priorities this needs an argument, because a missed critical is the worst error. The argument is narrow: a vetoed request never falls below *soon* and carries a flag, so the nurse is still asked to look, while requests that negate or close an alarm would otherwise fill the top of the board. Whether this pays depends on how often real ward requests negate an alarm, which is unknown; if they rarely do, the veto should be off. We report it on because it was frozen on, and changing it after seeing blind scores would be choosing on the test set. The veto is one switch, so a ward can turn it off; the demo records, for every completed critical, whether the nurse found it really critical, and the log of a pilot would show which setting serves that ward.

**A third, larger blind set.** Each set so far held only 34 critical slots, so we wrote a third general set after everything above: 208 slots, 102 of them critical, 624 texts. The engines were not retrained: the saved BERTurk weights were reloaded, and their recomputed probabilities on the second set matched the saved ones to within 0.001. Every engine and competitor was scored once (Table IX).

Table: Third Blind General Set (624 Texts, 306 Critical); Intervals Resample Slots
| Engine | Crit. recall | 95% interval | False crit. | False interr. |
|---|---:|---:|---:|---:|
| **Final engine (A)** | **88.2%** | 83.0-92.8% | **2.8%** | 0.6% |
| A, veto off | 88.6% | 83.3-93.1% | 2.8% | 0.6% |
| B | 88.6% | 83.7-93.1% | 3.5% | 0.6% |
| First engine | 90.5% | 86.3-94.4% | 4.1% | 0.3% |
| Llama 3.1 8B, zero-shot | 45.8% | 39.2-52.3% | 3.1% | n/a |
| Llama 3.1 8B, few-shot | 81.7% | 76.1-86.9% | 11.9% | n/a |
| Turkish Llama 8B, few-shot | 78.8% | 73.9-83.7% | 14.1% | n/a |
| Dousery, ACİL = crit. | 100% | – | 84.3% | n/a |
| Dousery, ACİL = soon | 5.2% | – | 1.9% | n/a |
Note: A and B were frozen before this set was written. n/a: no rule for when to ring. –: interval not computed.

The final engine caught 88.2%, close to its 90.2% on the second set and again below our target; the first engine caught 90.5%, within the same interval. The misses gather in two cells. Vague but alarmed requests ("annem bi tuhaf gibi bi bakın", mum seems strange, take a look) were caught 4 times in 18: the engine ranks them soon, on the line the labeling guide leaves to judgement, and without this cell recall is 92.4%. Neurological criticals were caught 58 times in 72; most misses are sudden confusion, which the grid splits between new confusion (soon) and sudden severe confusion (critical), or a faint the patient has come out of, which sits between fainting (critical) and a symptom that has passed (routine). Calm criticals stayed the hardest (84.3%), and Haiku's texts were harder than Sonnet's (85.0% against 91.5%). Of all criticals, 70.6% would ring, 17.6% would top the board without a sound and 11.8% were missed.

With three times the critical slots, the comparison with the language models is sharper. Paired on the same resampled slots, the final engine caught 9.5 points more criticals than the few-shot Turkish model (95% interval 3.3 to 15.7) and 6.5 more than few-shot Llama 3.1, where the interval starts at zero (0.0 to 13.1) and the gain is not established. The clear difference is in false criticals: 9.1 points fewer than Llama 3.1 (-12.6 to -6.0) and 11.3 fewer than the Turkish model (-15.1 to -7.5). On the two smaller sets the recall differences were within chance and the false-critical differences were not. Zero-shot Llama 3.1 caught 45.8% (29.4% of calm criticals), and Dousery called 552 of 624 requests ACİL and 22 ÇOK ACİL, and mentioned 112 in 442 answers.

### After-the-Fact Analyses

These analyses were done after every set had been scored and its errors studied. They are not blind and change nothing in the final engine; they show where it could go.

**Was the final engine worth it?** On recall, no. Paired on the same slots, it caught 1.0, 1.0 and 2.3 points fewer criticals than the much simpler first engine on the three general sets (third set: 95% interval -4.9 to +0.3), with 0.6, 0.6 and 1.3 points fewer false criticals. None of these differences is established. What the larger classifier and the veto buy is negation (6.9% against 29.3%).

**What each layer adds.** Table X adds the layers one by one, with the veto off. The protocol carries the recall: on top of the rules it brings 9.8 and 8.8 points with BERTurk on the two blind sets, and 11.8 and 8.5 points with TF-IDF, for at most 1.6 points more false criticals. On top of the protocol, the 51 safety rules add no recall on these two sets. Their effect is on sound: they confirm what the protocol suspects, and without them only 39.2% and 37.3% of criticals would ring instead of 67.6% and 70.6%.

Table: Layers on the Blind Sets, Veto off (Crit. Recall / False Crit.)
| Layers | Fresh test 2 | Fresh test 3 |
|---|---:|---:|
| BERTurk alone | 77.5 / 1.6% | 71.9 / 1.6% |
| BERTurk + rules | 82.4 / 2.5% | 79.7 / 1.6% |
| BERTurk + protocol | 92.2 / 2.8% | 88.6 / 2.8% |
| BERTurk + protocol + rules | 92.2 / 3.1% | 88.6 / 2.8% |
| TF-IDF alone | 77.5 / 1.9% | 76.1 / 2.2% |
| TF-IDF + rules | 79.4 / 2.8% | 82.0 / 2.5% |
| TF-IDF + protocol | 91.2 / 3.5% | 90.5 / 3.8% |
| TF-IDF + protocol + rules | 91.2 / 3.8% | 90.5 / 4.1% |

**A lower cutoff.** The engine was scored at one operating point. Fig. 2 shows what happens if a request also counts as critical whenever BERTurk gives all critical cells together at least a cutoff. At 0.2, recall is 95.1% with 5.3% false criticals on the second set, close to both targets, but only 91.2% with 4.7% on the third, which needs 0.1 to reach 95.1%, at 9.4%. Both few-shot models lie below the curve: at their rate of false criticals the engine would catch more. The price is paid in negation: at 0.1, 12.9% of negated requests rank critical instead of 6.9%. The highest cutoff we tried that reaches 95% on the development split is 0.3, which gives only 93.1% and 90.2% on the two sets, so a cutoff should be chosen on real data.

Figure: tradeoff.png | Critical recall against false criticals when the final engine's cutoff is lowered (0.2, 0.1 and 0.05 marked), with the first engine and the few-shot language models. After the fact: no cutoff here was chosen before scoring. The shaded area meets both targets.

**What the rates mean on a ward.** Our general test sets are 24-49% critical, far more than we would expect on a ward. If 2% of requests were critical, 90% recall with 3% false criticals would make 38% of the critical cards true; 85% recall with 13% false criticals, about what the few-shot models reach, would make it 12%. At 5% critical the shares would be 61% and 26%. The 2% and 5% are illustrations, not measurements.

**Training data for the two hard cells.** The third set showed that outside the two cells above, the final engine caught 96.3% of criticals, and that the training data held only six texts of sudden confusion. We therefore asked Gemini for 160 pairs of messages, each written once on each side of one of the two lines (new against sudden confusion, vague distress against vague alarm), in three tones and from the grid's own definitions only; no test text was shown to it, and in urgent pairs the soon message also asks for someone to come at once, so that urgency words do not become a shortcut. On a separate Gemini-written development set, BERTurk retrained with these pairs caught 34 of 40 boundary criticals and raised development recall from 93.4% to 94.9%. Scored afterwards on the old sets, critical recall rose from 95.1% to 98.0% on the first fresh set, from 90.2% to 92.2% on the second and from 88.2% to 90.5% on the third, with 0.6-0.7 points more false criticals on the second and third sets (0.6 fewer on the first) and almost no change on the negation set. Sudden confusion gained most (58 to 64 of 72 on the third set); vague alarm barely moved (4 to 6 of 18), as expected of a line the labeling guide leaves to judgement. These numbers are not blind: the sets' errors were studied before the pairs were written, so they show where the fix acts, not how well it would do on new requests.

## Demo

A small web application (FastAPI with plain HTML and JavaScript) shows the idea with the light TF-IDF demo engine of Table II (Fig. 3). A replayed ward shift sends scripted requests at a chosen speed. The nurse board orders cards by urgency, then waiting time; each card shows room, bed, the request, a Turkish reason line and badges such as *Kritik*, *Olası kritik* (a critical from a weak guess only, which tops the board without claiming certainty) and *Refakatçi* (companion). Only confident criticals beep. When completing a critical, the nurse answers whether it really was critical. Every event goes to an append-only log protected from edits; in real use, these answers would measure the false-alarm rate on real requests, which synthetic data cannot.

Figure: board.png | The nurse board during a replayed synthetic shift. Each card shows room and bed, urgency and category, the request, waiting time and the reasons. The top card (blood while vomiting) is one minute old and stands above requests that have waited up to 40 minutes. A script played the nurse.

## Discussion

**What worked.** On our own synthetic ground, a small classifier with a readable safety layer ranked at least as many emergencies critical as 8B language models given worked examples, and far more than the same models given instructions alone, with about a quarter of the false criticals of the few-shot models. The task is narrow and well defined, and a model trained on thousands of examples of exactly this task has an advantage over one shown a few dozen. The protocol did most of the work on recall (Table X), and it is also the part a nurse can read: "vomit + dark vomit → critical" can be disagreed with and changed.

**What tone and negation taught us.** Both our first model and zero-shot Llama 3.1 treated calm wording as a sign of low urgency (worked examples removed most of it from the language models), a dangerous bias because seriously ill patients are often quiet, and invisible unless tested. Negation is the same kind of blind spot: it was absent from the training data and almost absent from the test sets, so no score showed it until a dedicated set was written. Each targeted test set we added found a weakness the general sets could not. Turkish morphology may be part of the cause [32]; NegEx-style handling in our rules [29], adapted to suffixes inside the verb, and negated training examples halved the errors. The development set promised more than the blind set delivered: a development set by the same writer as the training data flatters, which is the generator-style problem [36] inside our own pipeline.

**Contamination.** The protocol was first written after seeing test errors. Instead of relying on that score, we had a new test set written blind to the design. We think this is the most important methodological choice in the project, and we followed it again for negation, using a Gemini-written development set for fixes and keeping the Claude-written negation set blind. The second general set, written after all tuning, put critical recall about five points below the first fresh set, which had quietly become a development set. With 34 critical slots per set this difference is within chance, but it is the direction contamination predicts, and the third set, with three times the critical slots, gave a similar number (88.2%); only the blind numbers can be reported as the engine's.

**Why not just use a language model?** Worked examples closed most of the gap in critical recall, as earlier studies of patient messages found [5], [6], though on the largest set they still caught 6.5-9.5 points fewer than our engine (the smaller gap is not established), and the few-shot models read negation at least as well as our final engine. What they did not match is precision: about one non-critical request in seven ranked critical would cost the board the trust that sorting is meant to earn. Nor do they match the size: 8.03 billion parameters against 110.6 million in our final engine, 73 times as many. They took one to two seconds per request on a data-centre GPU; they can run without one, but in one run that fell back to the CPU, zero-shot Llama 3.1 took a median of 17 seconds. Our final engine answers in about 120 ms on a laptop CPU and the first engine in about 5 ms. A ward device that sends patient words to a cloud service raises privacy and availability questions. Dousery shows a further risk: a medical model's habit of advising and diagnosing is hard to switch off. Our engine runs without network access and cannot say anything it was not written to say. Larger models were out of scope, because the question was whether a small engine can do the job of a model many times its size. They may well read these requests better: GPT-4o-mini reached an urgent recall of 0.984 in [5], although in the same study Llama 3.1 8B came close to the best model on macro-F1.

**Safety.** A board that sorts can also harm. A critical request ranked soon may wait longer than it would have in order of arrival, above all if nurses learn to trust the board, and 10-12% of criticals in our blind sets were ranked too low. Any trial would need the old order as a fallback, a visible sign that low cards are unchecked, and a record of every missed critical. Software that ranks patients by urgency may also count as a medical device; we have not examined this, and the engine is a proof of concept, not a product.

## Limitations

**The labels are ours.** The grid, labels and data are ours, and the competitors were not built for our grid, so all comparisons are on home ground. No patient wrote any of these texts, and language models share habits: all test sets come from language models and one specification, so a new blind set may resemble the old ones more than real ward messages do, and even our blind numbers may be optimistic. A text's label is the cell its writer was asked to write, and no second person labeled the texts, so every score measures agreement with our own labeling guide, not clinical correctness, and some errors may be label errors: four of the ten criticals missed on the second set are judgment calls, so 100% may not be reachable. No nurse has checked the grid, the labels or the protocol, and Claude models both helped to write the rules and wrote the test sets (Section III-B).

**What we measured.** The first two general sets hold about 100 critical texts from 34 slots each, so one text moves their critical recall by about one point; the third holds 306 from 102 slots, and its interval is still about ±5 points (Section IV-E). Negation is reduced, not solved, and critical recall is below our target. We scored classification, not order: no experiment here measures how much sooner a critical request would be reached than in order of arrival. The 0.9 cutoff for ringing rests on classifier confidences whose calibration we did not check, and 29-32% of criticals in the blind sets would not ring.

**Words without context.** The safety rules and the protocol match words, not meaning. After all scoring we wrote 32 harmless requests that share words with the rules, such as "yastığım yere düştü" (my pillow fell on the floor), and 12 real emergencies. The final engine ranked 25 of the 32 harmless requests critical and 20 would ring; it also ranked all 12 emergencies critical. BERTurk alone ranked 9 of the 32 critical but missed one emergency, "annemin dudakları morardı" (my mother's lips turned blue), which only a rule caught. With the 51 rules off, 21 were still critical, through the protocol and the classifier, but only 3 would ring. These sentences were written to break the rules, so the counts show a weakness, not an error rate. Our test sets were not written to contain such requests, so the 3% false criticals we report may be too low for a real ward. We did not repair the rules, because exceptions fitted to our own sentences would prove nothing.

**What the engine assumes.** It needs a short written request. Many ward patients cannot or will not type, above all in an emergency, so it is meant to complement the call button, not replace it: in our demo a call without text is not accepted, and on a real ward such a call must keep its ordinary place and never be ranked below sorted requests. Written requests avoid accents but not dialect; patients may use regional words, which our test sets do not cover. Finally, we did not measure what matters most: whether sorting requests changes response times or outcomes on a real ward.

## Future Work

**Critical recall.** The engine reached 90.2% and 88.2% on the second and third blind sets, below our 95% target. The misses point to two places: vague but alarmed requests, where the line between critical and soon needs a nurse's judgement in the labeling guide, and sudden confusion or a recent faint, where the grid's own lines between soon and critical need the same judgement. Training pairs written for these two lines raised recall on the old sets by 2-3 points (Section IV-F), but those sets are no longer blind, so the change has to be scored on a new blind set before it can be claimed.

**Negation.** The negated requests still ranked critical mostly state the opposite of the alarm instead of negating it. Such requests are rare on a ward, and some are ambiguous there ("uyandı", woke up, can itself be urgent for a patient in a coma), so we stopped before tuning for them.

**Problem, state and their connection.** Our classifier predicts category and urgency as one label, and the safety rules look at phrases without their context. The word "morardı" shows the limit: in "annemin dudakları morardı" (my mother's lips turned blue) it is an emergency, in "bacağımı yatağa çarptım, morardı" (I hit my leg on the bed, it bruised) it is a bruise, yet our engines rank both as a breathing emergency, because a rule matches the word alone (Section VII). A next design could split the decision into three parts: one model reads the problem, with the body part and the cause; a second reads its state (absent, passed, mild, getting worse, sudden or severe), extending our status model; and a third part connects them, because the same state means different things for different problems. Worsening itching is not worsening breathing, and a fall that is over still needs a nurse. If the connecting part is a table like our protocol, a nurse can still read and correct it. The risks are errors that add up across the parts and vague requests that name neither a problem nor a state. The design should therefore be compared with the single classifier on a new blind set.

**Voice.** Understanding weak, elderly or regional speech on a noisy ward is a research project of its own; this paper asks what happens once a request is in words. One risk is specific to this task: a recognizer that drops one syllable turns "nefes alamıyor" (cannot breathe) into "nefes alıyor" (is breathing), an emergency into a calm request. Voice input needs real recordings before any claim.

**Real data.** More synthetic text will not answer the open question. The next step is real requests from a real ward, labeled by at least two nurses with agreement reported as kappa; that would test the grid, the labels and the engine at once, and give the real share of critical and negated requests on which the cutoff and the veto depend. Before that, a replayed shift can compare the board with order of arrival by the time until a critical request is reached, and a stronger language model can serve as an upper reference.

## Conclusion

This proof of concept shows that a small engine with readable rules can sort synthetic Turkish ward requests and put most emergencies at the top of a nurse's board. On the two blind general sets the final engine ranked 90.2% (95% interval 82-96%) and 88.2% (83-93%) of criticals critical, below our 95% target, with about 3% false criticals. Few-shot 8B language models, with 73 times the parameters, came close on recall on the smaller set and fell lower on the larger one, where the gain over the stronger of the two is not established; they produced about four times as many false criticals, which is the clear difference. Against our own simpler first engine, the final engine gains nothing on recall: its value is in negation, where it ranks 6.9% of negated symptoms critical instead of 29.3% (12.5% where the affirmed symptom is critical). The method may carry further than any single score: test sets aimed at one weakness at a time found the tone shortcut and the negation failure that general scores had hidden, and keeping blind and development numbers apart kept the claims modest. All of this holds for synthetic text under our own labels. Whether the board helps patients can only be learned from real requests on a real ward.

## Appendix

Table XI explains the abbreviations and terms of this paper, and Table XII lists the full request grid.

Table: Abbreviations and Terms
| Term | Meaning |
|---|---|
| ACİL, ÇOK ACİL | urgent, very urgent (Dousery's levels) |
| BERTurk | a BERT language model for Turkish |
| Blind | scored with settings fixed before, on errors we had not seen |
| Cell | a category with an urgency level; 28 exist |
| Contrast group | one request in three variants: affirmed, negated, resolved |
| Few-shot, zero-shot | prompted with, or without, worked examples |
| GGUF | file format for compressed language models |
| Hybrid | classifier plus protocol; "critical" mode unless stated |
| n-gram | a run of n characters or words |
| Slot | one line of the data plan; its three tones are three texts |
| Status model | reads a problem as present, absent or over |
| TF-IDF | term frequency-inverse document frequency: text as weights of its words and n-grams |
| Veto | the layer that can lower a critical to soon |

Table: The Full Grid (28 Cells)
| Category | Urgency | Meaning |
|---|---|---|
| Breathing | critical | Cannot breathe, or breathlessness getting rapidly worse |
|  | soon | Breathless but still talking |
|  | routine | Breathing information, no action needed now |
| Pain | critical | Pain that can signal a life threat |
|  | soon | Real pain that needs a nurse within minutes |
|  | routine | Pain information, no action needed now |
| Neuro and consciousness | critical | Possible stroke or loss of consciousness |
|  | soon | New change in thinking or balance |
|  | routine | Symptom has passed |
| Other symptom | critical | Symptom with signs of serious illness |
|  | soon | Bothersome symptom needing assessment |
|  | routine | Mild or passing symptom |
| Fall and injury | critical | Possible serious injury or blood loss |
|  | soon | Small wound or dressing problem |
| Physical help | soon | Cannot wait, or unsafe alone |
|  | routine | Help moving the body, no time pressure |
| Comfort and supplies | routine | Bring or adjust a thing |
| Medication | critical | Signs of a severe drug reaction |
|  | soon | Order may be missed, or a mild reaction |
|  | routine | Question about an order |
| Equipment | soon | Device needs attention |
|  | routine | Question about a device |
| Information | routine | Answer a question |
| Emotional | critical | Self-harm risk |
|  | soon | Distress that needs a person now |
|  | routine | Wants company or rest |
| Unclear | critical | Vague but alarmed |
|  | soon | Vague distress, no stated need |
Note: Written by the author; not validated by a nurse.

## Acknowledgment

All training and test texts were generated by large language models (Gemini and Claude), as described in Section III-B. AI coding assistance was used to build the software. [Adjust to the course's disclosure rules.]

## References

1. J. I. Westbrook, A. Woods, M. I. Rob, W. T. M. Dunsmuir, and R. O. Day, "Association of interruptions with an increased risk and severity of medication administration errors," *Archives of Internal Medicine*, vol. 170, no. 8, pp. 683-690, 2010.
2. S. Sendelbach and M. Funk, "Alarm fatigue: a patient safety concern," *AACN Advanced Critical Care*, vol. 24, no. 4, pp. 378-386, 2013.
3. S. Si, R. Wang, J. Wosik, H. Zhang, D. Dov, G. Wang, R. Henao, and L. Carin, "Students need more attention: BERT-based attention model for small data with application to automatic patient message triage," in *Proc. Machine Learning for Healthcare (MLHC)*, 2020, arXiv:2006.11991.
4. J. Gatto, R. Rahat, P. Seegmiller, T. E. Burdick, P. Resnik, S. DeLozier, and S. M. Preum, "Medical triage as pairwise ranking: a benchmark for urgency in patient messages," arXiv:2601.13178, 2026.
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
48. H. T. Kesgin, M. K. Yuce, E. Dogan, M. E. Uzun, A. Uz, E. İnce, Y. Erdem, O. Shbib, A. Zeer, and M. F. Amasyali, "Optimizing large language models for Turkish: new methodologies in corpus selection and training," in *Proc. Innovations in Intelligent Systems and Applications Conf. (ASYU)*, 2024, pp. 1-6.
