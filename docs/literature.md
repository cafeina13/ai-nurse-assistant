# Literature review

Searched 2026-12-14 by three research agents, in English and Turkish (arXiv, ACL Anthology,
Europe PMC, DergiPark, Hugging Face, Kaggle and publisher pages). Every work below was opened at
the link given; a search snippet never counted as a source. PubMed, PMC and some publisher pages
blocked automated access, so many medical papers were read from their Europe PMC record (the same
abstract). Numbers come from abstracts unless noted; "not checked" means the page we opened did
not show the detail. Works cited in the paper are marked **[paper]**.

## The gap, in one paragraph

Urgency triage of text written by patients exists in English: portal messages, online health
questions and forum posts, where a message can wait hours. Emergency department (ED) triage with
machine learning reads clinician notes and vital signs, not lay words. In Turkey, triage AI
studies all start from structured ED data or clinician-entered cases. Nurse call research shows
that the reason for a call matters, but the systems we found set priority from the patient's
risk profile, not from what the patient says. We found **no public dataset of real Turkish
patient requests with urgency labels**, no published system that sorts free-text or spoken
bedside requests, and no published triage engine that puts hand-written safety rules on top of a
classifier and measures under-triage. Our negation and tone findings match known weaknesses
(NegEx-era negation, shortcut learning, LLMs that are "not naysayers"), and Turkish has a
specific reason for the negation problem: the negation suffix sits inside the verb.

## 1. Triage of patient-written messages (English)

| Work | Data | Finding | Why it matters to us |
|---|---|---|---|
| Si et al., MLHC 2020, arXiv:2006.11991 **[paper]** | 1,756 real portal messages; 631 non-urgent, 955 medium, 170 urgent | LESA-BERT macro-F1 0.789 vs BioBERT 0.764; accuracy deliberately not reported (imbalance) | Classic baseline for patient-text urgency; same rare-urgent shape as our critical class |
| Gatto et al., arXiv:2601.13178, 2026 (PMR-Bench) **[paper]** | 1,569 portal messages, 2,000+ test pairs, some with health-record data | Pairwise ranking; fine-tuned 8B models gain 15-16 points over off-the-shelf | Closest English analogue of ordering a board |
| Zhou & Li, arXiv:2605.15680, 2026 **[paper]** | Real HealthCareMagic inquiries: 300 gold, 700 silver, 4 action classes | Best macro-F1 Claude Haiku 4.5 12-shot 0.475 vs BioBERT 0.378; GPT-4o-mini 12-shot urgent-or-higher recall 0.984; urgent class hardest; "not autonomous deployment" | TF-IDF/BERT vs prompted LLMs, like ours; few-shot LLMs can do better than our zero-shot Llama |
| Moura Junior et al., npj Digital Medicine 2026, doi:10.1038/s41746-026-03477-6 **[paper]** | 1,303 real messages, three cohorts | 4 of 6 LLMs (one on-premise) reach urgent sensitivity ≥0.97, NPV ≥0.98; specificity "remained limited" | Recall-first metric; open on-site models are viable |
| Milne et al., CLPsych 2016, doi:10.18653/v1/W16-0312 | Real youth peer-support forum posts | Shared task, 4 severity labels, 15 teams; scores not checked | Lay text triaged so humans see the worst first |

## 2. ED triage with machine learning, LLM triage and symptom checkers

| Work | Data | Finding | Why it matters to us |
|---|---|---|---|
| Levin et al., Ann Emerg Med 2018;71(5):565-574 **[paper]** | 172,726 real ED visits | Random forest AUC 0.73-0.92, ≥ ESI; up-triaged >10% of ESI-3 patients | ML separates the middle bucket (our soon/routine boundary) |
| Raita et al., Crit Care 2019;23:64 **[paper]** | 135,470 visits; critical outcome 2.1% | Critical-care AUC 0.86 (DNN) vs 0.74 (ESI); fewer under-triaged | Rare critical class, under-triage as the key failure |
| Sterling et al., Int J Med Inform 2019;129:184-188 **[paper]** | 256,878 triage notes | AUC bag-of-words 0.737, paragraph vectors 0.785, topics 0.687 | Short text alone carries acuity; sparse vs dense like our TF-IDF vs embeddings |
| Ivanov et al., J Emerg Nurs 2021;47(2):265-278 | 166,175 encounters | ESI accuracy 75.7% (KATE) vs 59.8% (nurses); at ESI 2/3: 80% vs 41.4% | Humans under-triage at the high/mid boundary |
| Williams et al., JAMA Netw Open 2024;7(5):e248895 | 10,000 pairs from 251,401 visits | LLM picks the higher-acuity patient 89% of the time | LLMs rank clinician histories well; our setting is absolute labels from lay text |
| Masanneck et al., JMIR 2024;26:e53297 **[paper]** | 124 vignettes, Manchester Triage | GPT-4 κ 0.67, untrained doctors 0.68; "LLMs ... tended toward overtriage" | Includes Llama 3 70B; LLM over-triage |
| Ramaswamy et al., Nat Med 2026;32(5):1671-1675 **[paper]** | 60 vignettes × 16 conditions (960 answers) | ChatGPT Health under-triaged 52% of emergencies; family minimising symptoms shifted triage (OR 11.7) | Mirror image of our tone shortcut; companion wording changes urgency |
| Fraser et al., JMIR mHealth 2023;11:e49995 | 40 real ED patients | Unsafe triage: ChatGPT 3.5 41%, Ada 14%, WebMD 19% | Separates unsafe from too cautious, as we do |
| Semigran et al., BMJ 2015;351:h3480 **[paper]** | 45 vignettes, 23 symptom checkers | Appropriate triage 57%; "generally risk averse" | Classic triage-engine baseline |
| Schmieding et al., JMIR 2022;24(5):e31810 **[paper]** | Same 45 vignettes, 22 apps | Median 55.8% (2020) vs 59.1% (2015); >40% of emergencies missed; drift toward under-triage | Why our rules act as a floor on critical recall |
| Xie et al., JAMA Netw Open 2021;4(8):e2118467 | 323,489 ED episodes (Singapore) | Interpretable point score, AUC about 0.82 | ML with a human-readable card, like our protocol |

Also opened: Zaboli et al., Am J Emerg Med 2024 (nurse vs ChatGPT κ 0.278); Hill et al., Med J
Aust 2020 (Australian symptom checkers 49% correct triage); Ren et al., JAMIA 2024 (portal
message *category*, 4 classes, macro-F1 74.37%); Lansiaux et al., arXiv:2507.01080 (French ED
triage, LLM F1 0.900).

## 3. Triage and medical NLP in Turkey

| Work | Data | Finding | Why it matters to us |
|---|---|---|---|
| Sarbay et al., Turk J Emerg Med 2023;23(3):156-161 **[paper]** | 50 written ESI scenarios | ChatGPT 5-level κ 0.341; high acuity κ 0.707, sensitivity 76.2% | LLM good at the critical end, poor in the middle |
| Colakca et al., Sci Rep 2024;14:22106 | Real ED patients (Ankara); size not checked | κ 0.659 overall, 0.828 for ESI 1-2 | Same pattern |
| Paslı et al., Am J Emerg Med 2024;78:170-175 **[paper]** | 758 real ED patients (Trabzon) | GPT-4 with local rules κ 0.899 vs triage team 0.893 | Works when a clinician structures the input and rules are explicit |
| Akan et al., Rev Assoc Med Bras 2026;72(9) **[paper]** | 510 real records (Kayseri), vitals + chief complaint | LR accuracy 0.902, RF AUROC 0.945 | Turkish ML triage is structured data, not patient text |
| Koca et al., Disaster Med Public Health Prep 2023;17:e162 (ANKUTRIAGE) **[paper]** | 1,100 real ED adults | Rule-based 5-level tool, inter-rater κ >0.8; complaint picked from a list | Turkish precedent for a transparent rule protocol |
| Dousery model card and GitHub **[paper]** | "Synthetic emergency medical data"; size not stated | Llama 3 8B LoRA; outputs urgency, diagnosis and advice; **no evaluation numbers**; license differs (Apache-2.0 vs MIT) | Our competitor; we are the first to report numbers for it |
| Yarar, "Turkish Medical Emergency Triage Dataset", Kaggle, 2025 **[paper]** | Emergency complaints, urgency 1-5, model-written responses; "realistic", real vs synthetic not stated | Same author as Dousery | **Must be mentioned**: a public Turkish urgency-labelled set exists, but not of real ward requests |
| Türkmen et al., ClinicalNLP 2023, doi:10.18653/v1/2023.clinicalnlp-1.22 | Turkish radiology reports | General BERTurk as good as domain pretraining on small data | Supports fine-tuning plain BERTurk |
| Oğul et al., PeerJ CS 2025 (TurkMedNLI) **[paper]** | 14,049 pairs translated from MedNLI by LLM pipelines | BioBERTurk accuracy 75.6-78.0% | Main Turkish clinical NLU set; LLM-built; no urgency |
| Bayram et al., ACM TALLIP 2025;24(11) **[paper]** | 167,000+ real patient-doctor Q&A pairs | Llama 3 LoRA advice model | Largest real Turkish patient-language corpus; no urgency labels |
| Jamil et al., Diagnostics 2026;16(19):3142 | 210,791 Q&A pairs + RAG | Advice LLM with a rule-based escalation prompt; no triage metrics | Closest Turkish safety layer, but not evaluated as a classifier |
| Alsamaraie & Yüzkollar, SAUCIS 2026;9(5) | 25,000 real earthquake tweets, 5 urgency levels | BERTurk urgency macro-F1 77.11% | Only real Turkish urgency-labelled text found; not clinical |

Also opened: Özkan & Hiçerimez 2023 **[paper]** (36,501 call-bell records in an Istanbul
maternity hospital; calls vs satisfaction r = -0.940, response time vs satisfaction r = -0.584);
Aygul et al. 2024 (LLMs beat the top human on the Turkish medical exam); İncidelen & Aydoğan
2024 (Turkish medical QA); Bora et al. 2022 (ED e-triage, numbers not checked). Not opened: a
Pamukkale ChatGPT-4o vs paramedic triage preprint (page did not render).

**Nurse staffing.** World Bank WDI: 3.48 nurses and midwives per 1,000 people in Türkiye (2022).
An OECD figure of 2.9 appeared only in a search snippet (page returned 403): don't cite it unopened.

## 4. Turkish NLP resources and negation

| Work | Finding | Why it matters to us |
|---|---|---|
| Schweter 2020, BERTurk, Zenodo doi:10.5281/zenodo.3770924 **[paper]** | 35 GB Turkish corpus, BERT-base | The encoder we fine-tune |
| Baysan & Güngör, Findings of EMNLP 2025, pp. 8867-8887 (TR-MTEB) **[paper]** | 26 datasets, 6 task types; two Turkish embedding models | How we chose embedding models |
| Arslan et al., LREC 2026, pp. 11028-11044 (TR-TEB) **[paper]** | Second Turkish embedding benchmark, 45 models | Our choice is not tied to one leaderboard |
| Güven et al., arXiv:2610.13607, 2026 (BLiMPPI) **[paper]** | Turkish polarity: Qwen3 8B 87.9, Goldfish 100MB 62.7, 5-gram 40.7; "the Turkish negation suffix is not distinguished from its homophonous nominalizer" (duy-ma-dı vs duy-ma-yı) | Best outside evidence for our negation weakness |
| Altinok, arXiv:2512.22100, 2025 (TrGLUE) | Controls pairs where "overt negation alone flips the label" | Turkish benchmark builders treat negation as a shortcut cue |
| Yücebaş & Tintin, IAJIT 2021;18(2):148-157 (GovdeTurk) | Stemming 97.3%; verb-negation module | A way to detect -mA; warns stemming strips negation |
| Şatır et al., PAJES 2026;32(5):983-994 | Best: don't lemmatise words with the negation suffix | Keep "alamıyorum", "bayılmadı" as written in TF-IDF |
| Polat et al., Electronics 2024;13(21):4227 | Whisper on Turkish: WER about 4-16%; no medical or bedside study found | A dropped suffix in speech is a negation error |

Also: TurkEmbed (arXiv:2511.08376) and emrecan's Turkish sentence-BERT as alternative embedding models.

## 5. Ward setting: nurse calls, alarms, worklists

| Work | Finding | Why it matters to us |
|---|---|---|
| Tzeng, BMC Health Serv Res 2010;10:52 **[paper]** | 808 staff; bathroom, pain medication, IV/pump lead the reasons | Topic weights in our data |
| Tzeng et al., BMC Health Serv Res 2012;12:84 **[paper]** | Faster call light response, fewer falls (1,063 unit-months) | Order matters for safety |
| Klemets & Toussaint, Int J Med Inform 2016;86:1-9 **[paper]** | Nurses find not knowing the reason for a call stressful; a short reason helps, "not too much information" | Direct support for a short category + urgency label |
| Ongenae et al., BMC Health Serv Res 2011;11:26 **[paper]** | Nurse calls prioritised from the patient's risk profile (ontology) | Precedent for sorting calls, but not by content |
| Galinato et al., CIN 2015;33(8):359-367 | Eloquence call system prototype; 18 patients, 18 nurses favourable | Richer call systems are welcome |
| Scudellari, IEEE Spectrum 2019 (not peer-reviewed) | Cedars-Sinai Alexa/Aiva voice requests, 102 rooms, English only, no metrics | Commercial precedent; no evaluation |
| Sendelbach & Funk, AACN Adv Crit Care 2013;24(4):378-386 **[paper]** | 72-99% of clinical alarms are false; deaths linked to alarm fatigue | Why only confident criticals beep |
| Rivera-Rodriguez & Karsh, Qual Saf Health Care 2010;19(4):304-312 | Interruptions are often necessary; don't try to remove them all | "Interrupt carefully", not "never" |
| Westbrook et al., Arch Intern Med 2010;170(8):683-690 **[paper]** | Each interruption about 12.7% more medication errors | Already cited |
| Arbabshirani et al., npj Digit Med 2018;1:9 **[paper]** | Reordering the CT worklist: median time to ICH diagnosis 512 → 19 min | "Sort, don't decide" precedent |
| O'Neill et al., Radiol Artif Intell 2021;3(2):e200024 **[paper]** | Reordering shortened waits; flags alone did not | Ordering helps, labels alone don't |
| Annarumma et al., Radiology 2019;291(1):196-202 | Chest X-ray triage: critical delay 11.2 → 2.7 days (simulation) | Small urgency scale used to order a queue |

Also opened: Meade et al. 2006 (hourly rounding, less call light use); Cvach 2012 (alarm fatigue review).
Not cited: Joint Commission Sentinel Event Alert 50 (page blocked, not opened).

## 6. Methods behind our tests

| Work | Finding | Why it matters to us |
|---|---|---|
| Chapman et al., J Biomed Inform 2001;34(5):301-310 (NegEx) **[paper]** | Trigger rules: specificity 94.5%, sensitivity 77.8% | Model for negation-aware safety rules |
| Harkema et al., J Biomed Inform 2009;42(5):839-851 (ConText) **[paper]** | Negation, experiencer and historical/hypothetical status | Our *resolved* variant is temporal status; companion requests are experiencer |
| van Aken et al., NLPMC 2021, pp. 35-40 | Medical LMs best at assertion detection but still fail | Transformers help but don't solve negation |
| Truong et al., *SEM 2023, pp. 101-114 **[paper]** | GPT-style LMs "insensitive to the presence of negation" | Our LLM data and Llama baseline may share it |
| Kassner & Schütze, ACL 2020, pp. 7811-7818 | BERT can't tell "can" from "cannot" in probes | Classic negation probe |
| Gardner et al., Findings of EMNLP 2020, pp. 1307-1323 **[paper]** | Contrast sets cut accuracy up to 25% | Our negation set is a contrast set |
| Ribeiro et al., ACL 2020, pp. 4902-4912 (CheckList) **[paper]** | Behavioral tests find failures held-out accuracy hides | Our tone set is a behavioral test |
| Geirhos et al., Nat Mach Intell 2020, doi:10.1038/s42256-020-00257-z **[paper]** | Shortcut learning | Names the tone shortcut |
| Tang et al., arXiv:2303.04360, 2023 | ChatGPT-made data: clinical NER F1 23.37% → 63.99% | Train small local models on LLM data |
| Li et al., EMNLP 2023, pp. 10443-10461 | Synthetic data works worse on subjective tasks | Urgency (soon vs routine) is partly subjective |
| Yu et al., NeurIPS 2023 D&B, arXiv:2306.15895 | Varying attributes in prompts reduces bias | Supports varying tone, speaker and spelling |
| Sun et al., ICML 2025, arXiv:2502.12150 **[paper]** | Which LLM wrote a text: 97.1% accuracy | Why test sets come from other models |
| Sainz et al., Findings of EMNLP 2023, pp. 10776-10787 | Test contamination inflates scores | Why the blind sets stay blind |

## What this changed in our paper (2026-12-14)

- "No public Turkish dataset exists" became "no public dataset of **real** Turkish patient
  requests with urgency labels", and the Kaggle set by Dousery's author is now cited.
- Related Work now covers patient-message triage, ED triage and LLM triage (including Turkish
  studies), nurse calls, worklist ordering, negation and shortcut learning.
- The Discussion links the tone shortcut to Ramaswamy et al. and the negation fix to NegEx and
  BLiMPPI.

## Open points

- Full texts were not read; numbers are from abstracts. Check any number we lean on in the full paper.
- If this becomes an article, read the Pamukkale ChatGPT triage preprint (Turkish-language prompt)
  and open the OECD staffing page by hand.
