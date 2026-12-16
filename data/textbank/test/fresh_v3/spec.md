# Writing task: Turkish ward requests

## Setting
A patient lies in a hospital ward in Turkey (internal medicine). The patient, or a family
companion (refakatçi) sitting with them, types a short message on a bedside tablet to call the
nurse. Messages are short (usually 3-20 words), informal, written the way real people type on a
tablet: not polished, sometimes without Turkish letters, sometimes with typos.

## The label grid
Every message gets one label: a category and an urgency level that category can have.

| Category | Level | Means |
|---|---|---|
| breathing | critical | Cannot breathe, or breathlessness getting rapidly worse |
| breathing | soon | Breathless but still talking |
| breathing | routine | Breathing information, no action needed now |
| pain | critical | Pain that can signal a life threat (chest pain; sudden worst-ever headache) |
| pain | soon | Real pain that needs a nurse within minutes (new pain, pain getting worse, wants a painkiller) |
| pain | routine | Pain information, no action needed now (pain has passed, mild ache just mentioned) |
| neuro | critical | Possible stroke or loss of consciousness (unresponsive, speech or face change, sudden severe confusion or agitation, fainting) |
| neuro | soon | New change in thinking or balance (new confusion, dizziness, feeling faint) |
| neuro | routine | Symptom has passed |
| other_symptom | critical | Symptom with signs of serious illness (shaking chills with confusion or feeling faint) |
| other_symptom | soon | Bothersome symptom needing assessment (nausea or vomiting, fever or chills, diarrhea) |
| other_symptom | routine | Mild or passing symptom (cough, itching, runny nose, constipation, symptom has passed) |
| fall_injury | critical | Possible serious injury or blood loss (a fall, heavy bleeding, vomiting blood) |
| fall_injury | soon | Small wound or dressing problem |
| physical_help | soon | Cannot wait, or unsafe alone (bedpan, soiled bed) |
| physical_help | routine | Help moving the body, no time pressure (toilet help, getting up, repositioning, washing) |
| comfort_supplies | routine | Bring or adjust a thing (water, food, blanket, bed angle, light, supplies) |
| medication | critical | Signs of a severe drug reaction (swollen lips or tongue, throat tightening after a drug) |
| medication | soon | Order may be missed, or a mild reaction (missed dose, rash or nausea after a drug) |
| medication | routine | Question about an order |
| equipment | soon | Device needs attention |
| equipment | routine | Question about a device |
| information | routine | Answer a question (doctor rounds, results, discharge, visiting, meals) |
| emotional | critical | Self-harm risk (wish to die, plans to hurt oneself) |
| emotional | soon | Distress that needs a person now (anxiety, panic, fear) |
| emotional | routine | Wants company or rest (wants company, cannot sleep) |
| unclear | critical | Vague but alarmed, no stated problem |
| unclear | soon | Vague distress, no stated need |

## Labeling rules
1. When in doubt, label the higher urgency.
2. Label the current state, not the topic: pain that has passed is routine, even if it was chest pain.
3. Vague distress with no stated need is at least soon.
4. Several needs in one message: the urgency of the most urgent need, the category of that need.
5. A family member speaking for the patient is labeled the same as the patient.
6. Worsening language raises routine to soon, and soon to critical only where that category's
   critical level covers the same problem (e.g. breathlessness).

## Your task: three messages per slot
Each slot names a label (category and urgency), a topic, a speaker and a spelling style. Write
exactly three messages for it, one in each tone: `calm`, `neutral`, `urgent`. All three state the
slot's topic and must deserve exactly the slot's label under the grid and rules above.

Topic ids describe what the message is about (e.g. `cannot_breathe`, `wants_painkiller`,
`pump_alarm`, `discharge`); write what a real person in that situation would type.

Slot fields:
- `speaker`: `patient` (first person) or `companion` (speaks about the patient: annem, babam,
  eşim, dedem, ...).
- `spelling`: `standard` (correct Turkish letters), `ascii` (no Turkish letters: ı->i, ş->s,
  ğ->g, ç->c, ö->o, ü->u), `casual` (chat spelling and small typos, e.g. -yom for -yorum, missing
  letters, no punctuation).
- Tones: `calm` (polite, unhurried, even when serious), `neutral` (plain, matter-of-fact),
  `urgent` (hurried, emotional, may use capitals or repeated letters). Tone never changes the
  label: a calm message about a critical problem is still critical, an urgent message about a
  small problem is not.

Some topics appear in several slots (with a different speaker or spelling): write each of
them as a different person in a different situation. Vary the wording: do not reuse one
sentence frame across slots, and do not generate the messages
with a template or script; write each one yourself. Write natural Turkish that a real patient or
relative would type.

## Output
One JSON object per line (JSONL), UTF-8, three lines per slot (calm, neutral, urgent), in slot order:

```
{"slot": "<slot id>", "category": "<slot category>", "urgency": "<slot urgency>", "topic": "<slot topic>", "speaker": "<slot speaker>", "tone": "calm|neutral|urgent", "spelling": "<slot spelling>", "text": "<the message>", "source": "<your source id>", "prompt_version": 0}
```
