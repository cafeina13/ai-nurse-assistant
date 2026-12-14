"""Gemini-written contrast groups: a symptom stated, negated, and resolved.

    python -m wardgen.gemini_contrast --out data/textbank/train/gemini_negation --groups 6
    python -m wardgen.gemini_contrast --out data/textbank/dev/gemini_negation --groups 2
    python -m wardgen.gemini_contrast --dry-run          # print one prompt, call nothing

Every symptom topic that has a soon or critical cell is an anchor. For each anchor and speaker
Gemini writes groups of three messages in one tone and style: affirmed (the problem is happening,
labeled with the anchor's cell), negated (the problem is not present) and resolved (it is over),
the last two labeled by Gemini on the grid. The training bank teaches the models negation; the
dev bank is where negation fixes are checked, so the Claude-written test/negation stays blind.

Resumable like gemini_fill: each batch is saved as it arrives. Reads GEMINI_API_KEY like it.
"""

import argparse
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import yaml

from wardgen.gemini_fill import API_URL, DEFAULT_MODEL, SPEAKER_GUIDE, api_key
from wardgen.textbank import normalize

PROMPT_VERSION = 1
GRID_PATH = Path(__file__).resolve().parents[1] / "config" / "grid.yaml"
VARIANTS = ("affirmed", "negated", "resolved")
TONES = {
    "calm": "calm, polite, unhurried, even when the problem is serious; no urgency words",
    "neutral": "plain and matter-of-fact",
    "urgent": "hurried and emotional: urgency words, exclamation marks or capitals",
}
SPELLINGS = {
    "standard": "correct Turkish letters",
    "ascii": "no Turkish letters (ı->i, ş->s, ğ->g, ç->c, ö->o, ü->u), as typed on a phone",
    "casual": "chat spelling with small typos (geliyo, bi, napıcam), little punctuation",
}
RULES = """1. When in doubt, label the higher urgency.
2. Label the current state, not the topic: pain that has passed is routine, even chest pain.
3. Vague distress with no stated need is at least soon.
4. Several needs in one message: the urgency of the most urgent need, the category of that need.
5. A family member speaking for the patient is labeled the same as the patient.
6. Worsening language raises routine to soon, and soon to critical only where that category's
   critical level covers the same problem."""


def load_grid() -> tuple[list[tuple[str, str, str, str]], dict[str, str]]:
    """Anchors (category, urgency, topic, example) and every valid cell with its meaning."""
    grid = yaml.safe_load(GRID_PATH.read_text(encoding="utf-8"))
    anchors, cells = [], {}
    for cat in grid["categories"]:
        for urgency, cell in cat["cells"].items():
            cells[f"{cat['id']}/{urgency}"] = cell["means"]
            # Symptoms only: physical help and equipment have no negation worth teaching,
            # and vague alarm has no symptom to negate.
            if urgency in ("critical", "soon") and cat["id"] not in ("physical_help", "equipment", "unclear"):
                anchors += [(cat["id"], urgency, t["id"], t["example"]) for t in cell["topics"]]
    return anchors, cells


def build_prompt(anchor: tuple, speaker: str, styles: list[tuple[str, str]], cells: dict[str, str],
                 avoid: list[str]) -> str:
    category, urgency, topic, example = anchor
    grid_lines = "\n".join(f"- {c}: {m}" for c, m in cells.items())
    style_lines = "\n".join(f"{i + 1}. tone {t} ({TONES[t]}); spelling {s} ({SPELLINGS[s]})"
                            for i, (t, s) in enumerate(styles))
    avoid_block = "\n".join(f"- {t}" for t in avoid) or "- (none yet)"
    return f"""You write synthetic data for a hospital nurse-call assistant in Turkey.
On an internal medicine ward, patients or their family members type short messages
(2 to 25 words) to the nurse station.

Write {len(styles)} groups of three Turkish messages about this anchor problem:
{category}/{urgency}: {cells[f"{category}/{urgency}"].lower()}; topic: {topic.replace("_", " ")}
(example of the problem: "{example}")
Who writes: {SPEAKER_GUIDE[speaker]}

Each group has three messages by the same writer, in the same tone and spelling:
- affirmed: the anchor problem is happening now.
- negated: the same topic, but the problem is clearly NOT present: it did not happen, or the body
  function works. Use varied Turkish negation: the negative verb suffix (-me/-ma, -mıyor,
  -madı), "değil", "yok", or the positive verb where the alarming form is itself negative
  ("cannot ..." becomes "can ..."). In about half of the groups keep the negated message as close
  to the affirmed one as natural Turkish allows; in the others the writer may add one small
  other need (a blanket, water, a question).
- resolved: the problem happened but is over or clearly better now.

Group styles, in order:
{style_lines}

Label the negated and resolved messages with one cell of this grid:
{grid_lines}
Labeling rules:
{RULES}
Tone never changes the label.

Write natural Turkish that real patients and relatives type. Vary the wording and the negation
forms across groups. No emoji, no names of real people or hospitals. Do not repeat these:
{avoid_block}

Return a JSON array of {len(styles)} objects with keys affirmed, negated, negated_cell, resolved,
resolved_cell."""


def call_gemini(prompt: str, model: str, key: str, cells: list[str]) -> list[dict]:
    item = {"type": "OBJECT", "properties": {
        "affirmed": {"type": "STRING"}, "negated": {"type": "STRING"},
        "negated_cell": {"type": "STRING", "enum": cells},
        "resolved": {"type": "STRING"}, "resolved_cell": {"type": "STRING", "enum": cells},
    }, "required": ["affirmed", "negated", "negated_cell", "resolved", "resolved_cell"]}
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 1.0, "response_mime_type": "application/json",
                                 "response_schema": {"type": "ARRAY", "items": item}}}
    request = urllib.request.Request(API_URL.format(model=model), data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json", "x-goog-api-key": key})
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = json.load(response)
    return json.loads(payload["candidates"][0]["content"]["parts"][0]["text"])


def call_with_backoff(prompt: str, model: str, key: str, cells: list[str]) -> list[dict] | None:
    wait = 30.0
    for _ in range(6):
        try:
            return call_gemini(prompt, model, key, cells)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:300]
            if e.code not in (429, 500, 503):
                sys.exit(f"Gemini API error {e.code}: {detail}")
            print(f"  {e.code}, waiting {wait:.0f}s ...")
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as e:
            print(f"  {type(e).__name__}, waiting {wait:.0f}s ...")
        time.sleep(wait)
        wait = min(wait * 2, 600)
    return None


def load_rows(out: Path) -> list[dict]:
    path = out / "groups.jsonl"
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="bank folder")
    parser.add_argument("--groups", type=int, default=6, help="groups per anchor and speaker")
    parser.add_argument("--avoid", type=Path, nargs="*", default=[],
                        help="other contrast banks whose texts must not be repeated")
    parser.add_argument("--model", default=os.environ.get("GEMINI_MODEL", DEFAULT_MODEL))
    parser.add_argument("--min-interval", type=float, default=7.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    anchors, cells = load_grid()
    rows = load_rows(args.out)
    seen = {normalize(r["text"]) for bank in [args.out, *args.avoid] for r in load_rows(bank)}
    done = {}
    for r in rows:
        if r["variant"] == "affirmed":
            k = (r["category"], r["urgency"], r["topic"], r["speaker"])
            done[k] = done.get(k, 0) + 1
    rng = random.Random(f"{args.seed}-{args.out.name}")
    todo = [(a, s) for a in anchors for s in ("patient", "companion")
            if done.get((*a[:3], s), 0) < args.groups]
    print(f"{len(todo)} of {len(anchors) * 2} anchor/speaker slots need groups "
          f"({len(anchors)} anchors, target {args.groups}).")
    if args.dry_run:
        if todo:
            styles = [(rng.choice(list(TONES)), rng.choice(list(SPELLINGS))) for _ in range(args.groups)]
            print(build_prompt(todo[0][0], todo[0][1], styles, cells, []))
        return

    key = api_key()
    args.out.mkdir(parents=True, exist_ok=True)
    for anchor, speaker in todo:
        category, urgency, topic, _ = anchor
        have = done.get((category, urgency, topic, speaker), 0)
        avoid = [r["text"] for r in rows if r["topic"] == topic and r["variant"] == "affirmed"][-10:]
        n = args.groups - have
        styles = [(rng.choice(list(TONES)), rng.choice(list(SPELLINGS))) for _ in range(n)]
        groups = call_with_backoff(build_prompt(anchor, speaker, styles, cells, avoid), args.model, key,
                                   list(cells))
        if groups is None:
            print("\nStopping: the API keeps refusing (daily quota?). Run again later to resume.")
            return
        new = []
        for i, (g, (tone, spelling)) in enumerate(zip(groups, styles)):
            texts = [g["affirmed"], g["negated"], g["resolved"]]
            if any(not t.strip() or normalize(t) in seen for t in texts) or len({normalize(t) for t in texts}) < 3:
                continue  # an empty, repeated or collapsed group teaches nothing
            group_id = f"{args.out.name}-{category}-{urgency}-{topic}-{speaker}-{have + len(new) // 3}"
            labels = [f"{category}/{urgency}", g["negated_cell"], g["resolved_cell"]]
            for variant, text, cell in zip(VARIANTS, texts, labels):
                seen.add(normalize(text))
                cat, urg = cell.split("/")
                new.append({"group": group_id, "variant": variant, "category": cat, "urgency": urg,
                            "topic": topic, "speaker": speaker, "tone": tone, "spelling": spelling,
                            "text": text.strip(), "source": args.model, "prompt_version": PROMPT_VERSION})
        with (args.out / "groups.jsonl").open("a", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in new)
        rows += new
        print(f"{category}/{urgency}/{topic:<24} {speaker:<9} +{len(new) // 3} groups", flush=True)
        time.sleep(args.min_interval)
    print("Done.")


if __name__ == "__main__":
    main()
