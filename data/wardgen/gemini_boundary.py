"""Gemini-written boundary pairs: the same message on both sides of a soon/critical line of the grid.

    python -m wardgen.gemini_boundary --out data/textbank/train/gemini_boundary --pairs 40
    python -m wardgen.gemini_boundary --out data/textbank/dev/gemini_boundary --pairs 10 \
        --avoid data/textbank/train/gemini_boundary
    python -m wardgen.gemini_boundary --dry-run          # print one prompt, call nothing

Two cells hold most of the criticals every engine misses on the blind sets (docs/results.md 2.14):
vague alarm (unclear) and sudden confusion (neuro). The training bank has few examples of what
separates them from their soon neighbours, so the models never learned the line. Like the tone
bank and the negation bank, this bank teaches the line with examples, not word lists: each pair is
one writer, one tone, one spelling, once on the soon side and once on the critical side (prompt
version 2 makes urgent soon messages ask for someone now too, so urgency words are not a shortcut
to critical; urgent v1 pairs were dropped and rewritten with --tones urgent). The
prompts use only the grid's own definitions and its rule that tone never changes the label; no
test text was used. Labels are fixed by the side of the pair.

Resumable: each batch is saved as it arrives. Reads GEMINI_API_KEY like gemini_fill.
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

from wardgen.gemini_contrast import RULES, SPELLINGS, TONES, load_grid, load_rows
from wardgen.gemini_fill import API_URL, DEFAULT_MODEL, SPEAKER_GUIDE, api_key
from wardgen.textbank import normalize

PROMPT_VERSION = 2  # 2: urgent soon messages also ask for someone now (v1 had none)
# Each boundary: (category, topic id for the records, soon side, critical side). The side texts
# restate the grid's own cell meanings (data/config/grid.yaml) and the labeling rules.
BOUNDARIES = {
    "neuro_confusion": ("neuro", "confusion",
                        "neuro/soon: a NEW change in thinking that is mild or came on gradually: the person "
                        "seems a little confused, forgetful or slow, but still knows where they are and who "
                        "is with them",
                        "neuro/critical: SUDDEN or SEVERE confusion or agitation: it started all at once, or "
                        "the person no longer knows where they are or who is with them, talks nonsense, or "
                        "is suddenly very agitated"),
    "unclear_alarm": ("unclear", "vague_alarmed",
                      "unclear/soon: vague distress, no stated need: the writer feels unwell, off or uneasy "
                      "(or says the patient seems unwell) and wants someone to look, with nothing that says "
                      "it is serious",
                      "unclear/critical: vague but alarmed, no stated problem: the writer names no symptom, "
                      "but makes clear that something is seriously wrong or that someone must come now "
                      "(the patient looks very bad, something is very wrong, they fear the worst)"),
}


def build_prompt(boundary: str, speaker: str, styles: list[tuple[str, str]], avoid: list[str]) -> str:
    _, _, soon, critical = BOUNDARIES[boundary]
    style_lines = "\n".join(f"{i + 1}. tone {t} ({TONES[t]}); spelling {s} ({SPELLINGS[s]})"
                            for i, (t, s) in enumerate(styles))
    avoid_block = "\n".join(f"- {t}" for t in avoid) or "- (none yet)"
    return f"""You write synthetic data for a hospital nurse-call assistant in Turkey.
On an internal medicine ward, patients or their family members type short messages
(2 to 25 words) to the nurse station.

Write {len(styles)} pairs of Turkish messages. Each pair is written by the same person, in the same
tone and spelling, about a similar situation, once on each side of this line:
- soon side: {soon}
- critical side: {critical}
Who writes: {SPEAKER_GUIDE[speaker]}

Tone never changes the label: a calm, polite message can be on the critical side, and an excited
message can be on the soon side. What decides the side is what the message says, not how loudly
it says it. In an urgent pair, the soon message is just as hurried as the critical one: it also
asks for someone to come right away, with urgency words or exclamation marks; only what it reports
keeps it on the soon side. Keep the two messages of a pair as alike as natural Turkish allows,
apart from what puts them on their side.

Pair styles, in order:
{style_lines}

Labeling rules of the grid:
{RULES}

Write natural Turkish that real patients and relatives type. Vary the wording across pairs. No
emoji, no names of real people or hospitals. Do not repeat these:
{avoid_block}

Return a JSON array of {len(styles)} objects with keys soon and critical."""


def call_gemini(prompt: str, model: str, key: str) -> list[dict]:
    item = {"type": "OBJECT", "properties": {"soon": {"type": "STRING"}, "critical": {"type": "STRING"}},
            "required": ["soon", "critical"]}
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 1.0, "response_mime_type": "application/json",
                                 "response_schema": {"type": "ARRAY", "items": item}}}
    request = urllib.request.Request(API_URL.format(model=model), data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json", "x-goog-api-key": key})
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = json.load(response)
    return json.loads(payload["candidates"][0]["content"]["parts"][0]["text"])


def call_with_backoff(prompt: str, model: str, key: str) -> list[dict] | None:
    wait = 30.0
    for _ in range(6):
        try:
            return call_gemini(prompt, model, key)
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="bank folder")
    parser.add_argument("--pairs", type=int, default=40, help="pairs per boundary and speaker")
    parser.add_argument("--batch", type=int, default=8, help="pairs asked for per call")
    parser.add_argument("--avoid", type=Path, nargs="*", default=[], help="banks whose texts must not repeat")
    parser.add_argument("--model", default=os.environ.get("GEMINI_MODEL", DEFAULT_MODEL))
    parser.add_argument("--min-interval", type=float, default=7.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tones", default="calm,neutral,urgent",
                        help="tones to write, in turn (e.g. urgent, to refill only urgent pairs)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    load_grid()  # fails early if the grid file moved

    rows = load_rows(args.out)
    seen = {normalize(r["text"]) for bank in [args.out, *args.avoid] for r in load_rows(bank)}
    rng = random.Random(f"{args.seed}-{args.out.name}")
    slots = [(b, s) for b in BOUNDARIES for s in ("patient", "companion")]
    if args.dry_run:
        styles = [(rng.choice(list(TONES)), rng.choice(list(SPELLINGS))) for _ in range(args.batch)]
        print(build_prompt(*slots[0], styles, []))
        return
    key = api_key()
    args.out.mkdir(parents=True, exist_ok=True)
    for boundary, speaker in slots:
        category, topic, _, _ = BOUNDARIES[boundary]
        while True:
            have = sum(1 for r in rows if r["boundary"] == boundary and r["speaker"] == speaker
                       and r["urgency"] == "critical")
            if have >= args.pairs:
                break
            n = min(args.batch, args.pairs - have)
            # Tones balanced in every batch, so calm critical and urgent soon messages are never rare.
            tones = args.tones.split(",")
            styles = [(tones[(have + i) % len(tones)], rng.choice(list(SPELLINGS))) for i in range(n)]
            avoid = [r["text"] for r in rows if r["boundary"] == boundary][-12:]
            pairs = call_with_backoff(build_prompt(boundary, speaker, styles, avoid), args.model, key)
            if pairs is None:
                print("\nStopping: the API keeps refusing (daily quota?). Run again later to resume.")
                return
            new = []
            for i, (p, (tone, spelling)) in enumerate(zip(pairs, styles)):
                texts = [p["soon"].strip(), p["critical"].strip()]
                if any(not t or normalize(t) in seen for t in texts) or normalize(texts[0]) == normalize(texts[1]):
                    continue  # an empty, repeated or identical pair teaches nothing
                pair_id = f"{args.out.name}-{boundary}-{speaker}-p{PROMPT_VERSION}-{have + len(new) // 2}"
                for urgency, text in zip(("soon", "critical"), texts):
                    seen.add(normalize(text))
                    new.append({"group": pair_id, "boundary": boundary, "category": category, "urgency": urgency,
                                "topic": topic, "speaker": speaker, "tone": tone, "spelling": spelling,
                                "text": text, "source": args.model, "prompt_version": PROMPT_VERSION})
            with (args.out / "groups.jsonl").open("a", encoding="utf-8") as f:
                f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in new)
            rows += new
            print(f"{boundary:<16} {speaker:<9} +{len(new) // 2} pairs", flush=True)
            time.sleep(args.min_interval)
    print("Done.")


if __name__ == "__main__":
    main()
