"""Prompts for the competitor engines, built from the same grid our engine is trained on.

The zero-shot LLM gets exactly what a human labeler gets: every cell's meaning plus the
hard-case rules, so it is not handicapped by knowing less about the task.
"""

from pathlib import Path

import yaml

GRID = Path(__file__).resolve().parent.parent / "data" / "config" / "grid.yaml"

DOUSERY_SYSTEM = "Sen tıbbi aciliyet değerlendirmesi yapan bir asistansın."  # from its model card


def dousery_prompt(text: str) -> str:
    """The ChatML format shown on the model card (dousery/turkish-medical-triage-llama3-gguf)."""
    return (f"<|im_start|>system\n{DOUSERY_SYSTEM}<|im_end|>\n"
            f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n")


def load_grid(path: Path = GRID) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)["categories"]


def zero_shot_system(grid: list[dict]) -> str:
    lines = [
        "You triage messages that hospital patients or their relatives type to the nurse station "
        "on a Turkish internal medicine ward. Read the Turkish message and choose exactly one "
        "category and one urgency level from the table below. You never diagnose; you only sort "
        "the request so a nurse knows what it is and how soon to go.",
        "",
        "Categories and the urgency levels each can have:",
    ]
    for cat in grid:
        lines.append(f"- {cat['id']} ({cat['name']}; trip: {cat['trip']})")
        for urgency, cell in cat["cells"].items():
            topics = ", ".join(t["id"].replace("_", " ") for t in cell["topics"])
            lines.append(f"    - {urgency}: {cell['means']} (e.g. {topics})")
    lines += [
        "",
        "Rules:",
        "1. When in doubt, choose the higher urgency. A false alarm costs a walk; a miss can cost a life.",
        "2. Label the current state, not the topic: pain that has passed is routine.",
        "3. Vague distress with no stated need is at least soon (category unclear).",
        "4. Several needs in one message: the most urgent need decides category and urgency.",
        "5. A relative speaking for the patient is labeled the same as the patient.",
        "6. Use only a category/urgency pair listed above.",
        "",
        'Answer with JSON only: {"category": "<id>", "urgency": "critical|soon|routine"}.',
    ]
    return "\n".join(lines)


def zero_shot_schema(grid: list[dict]) -> dict:
    return {
        "type": "object",
        "properties": {
            "category": {"type": "string", "enum": [c["id"] for c in grid]},
            "urgency": {"type": "string", "enum": ["critical", "soon", "routine"]},
        },
        "required": ["category", "urgency"],
    }


FEW_SHOT = Path(__file__).resolve().parent / "fewshot.json"


def build_few_shot(textbank: Path, seed: int = 0) -> list[dict]:
    """Worked examples for the few-shot opponents, drawn only from our training banks (Gemini-written;
    every test set is Claude-written), by a fixed rule chosen before any few-shot run:
    one text per grid cell, four calm criticals (the tone shortcut) and three negated plus three
    resolved texts from contrast groups whose affirmed text is critical (the negation trap)."""
    import json
    import random

    def rows(bank: str) -> list[dict]:
        out = []
        for path in sorted((textbank / "train" / bank).glob("*.jsonl")):
            out += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        return out

    rng = random.Random(seed)
    picked = []
    general = rows("gemini")
    for cell in sorted({(r["category"], r["urgency"]) for r in general}):
        picked.append(rng.choice([r for r in general if (r["category"], r["urgency"]) == cell]))
    calm = [r for r in rows("gemini_tone") if r.get("tone") == "calm" and r["urgency"] == "critical"]
    rng.shuffle(calm)
    seen = set()
    for r in calm:
        if r["category"] not in seen and len(seen) < 4:
            seen.add(r["category"])
            picked.append(r)
    negation = rows("gemini_negation")
    critical_groups = {r["group"] for r in negation if r["variant"] == "affirmed" and r["urgency"] == "critical"}
    for variant in ("negated", "resolved"):
        pool = [r for r in negation if r["variant"] == variant and r["group"] in critical_groups]
        picked += rng.sample(pool, 3)
    rng.shuffle(picked)
    return [{"text": r["text"], "category": r["category"], "urgency": r["urgency"]} for r in picked]


def few_shot_messages(examples: list[dict]) -> list[dict]:
    import json
    messages = []
    for ex in examples:
        messages.append({"role": "user", "content": ex["text"]})
        messages.append({"role": "assistant", "content": json.dumps(
            {"category": ex["category"], "urgency": ex["urgency"]}, ensure_ascii=False)})
    return messages


if __name__ == "__main__":  # python -m compare.prompts  -> writes compare/fewshot.json
    import json
    examples = build_few_shot(GRID.parent.parent / "textbank")
    FEW_SHOT.write_text(json.dumps(examples, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(examples)} examples -> {FEW_SHOT}")
