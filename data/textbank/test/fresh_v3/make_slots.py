"""Deterministic slots for the third blind general set (2026-12-16).

Every grid topic as in test/fresh_v2, but each critical topic three times per writer (102
critical slots instead of 34) for a narrower recall interval; non-critical topics once per writer
(106 slots, as before). Speaker and spelling combine differently from fresh_v2. Each writer's
slots are split in two halves, one fresh agent per half.

    python data/textbank/test/fresh_v3/make_slots.py data/textbank/test/fresh_v3
"""
import json
import sys
from pathlib import Path

import yaml

grid = yaml.safe_load(Path("data/config/grid.yaml").read_text(encoding="utf-8"))["categories"]
speakers = ["companion", "patient"]
spellings = ["ascii", "standard", "casual", "standard"]  # half standard, as in fresh_v2
slots = {"S": [], "H": []}
i = 7  # offset so speaker and spelling combine differently from fresh_v2
for cat in grid:
    for urgency, cell in cat["cells"].items():
        for topic in cell["topics"]:
            for w in ("S", "H"):
                for _ in range(3 if urgency == "critical" else 1):
                    slots[w].append({"slot": f"{w}{len(slots[w]):03d}", "category": cat["id"], "urgency": urgency,
                                     "topic": topic["id"], "speaker": speakers[i % 2],
                                     "spelling": spellings[(i // 2) % 4]})
                    i += 1
out = Path(sys.argv[1])
for w, s in slots.items():
    half = (len(s) + 1) // 2
    for part, chunk in (("a", s[:half]), ("b", s[half:])):
        (out / f"slots_{w}{part}.json").write_text(json.dumps(chunk, ensure_ascii=False, indent=0), encoding="utf-8")
        print(w + part, len(chunk), sum(x["urgency"] == "critical" for x in chunk), "critical")
