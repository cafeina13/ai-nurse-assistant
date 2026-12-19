"""Time per request of the first and the final engine on this machine's CPU, one text at a time.

    uv run --with torch --with transformers python -m triage.latency --weights <folder>

<folder> holds the frozen BERTurk uncased weights (models/... in the output of the Kaggle notebook
ai-nurse-triage-final). Both engines run whole: classifier, protocol, rules, flags, and for the
final engine the veto. The final engine's decisions are compared with the saved replay, so the
timed engine is the frozen one. Writes experiments/latency_<date>.json.
"""

import argparse
import json
import platform
import statistics
import time
from datetime import date
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from triage.evaluate import EXPERIMENTS_DIR, load_examples
from triage.models import BertModel
from triage.stats import ENGINES, build

TRAIN = ("train/gemini", "train/gemini_tone", "train/gemini_negation")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--bank", default="test/fresh_v2")
    args = parser.parse_args()
    texts = [e.text for e in load_examples(args.bank)]

    bert = BertModel("dbmdz/bert-base-turkish-uncased", device="cpu")
    bert.tokenizer = AutoTokenizer.from_pretrained(args.weights)
    bert.model = AutoModelForSequenceClassification.from_pretrained(args.weights).eval()
    bert.classes = sorted({e.cell for b in TRAIN for e in load_examples(b)})
    final = build(*ENGINES["A"])
    saved = [r.cell for r in final.run_many(texts)]
    final.model.classifier = final.veto = bert
    engines = {"first engine (TF-IDF hybrid)": build(*ENGINES["TF-IDF hybrid"]), "final engine (A)": final}

    report = {"machine": platform.processor(), "torch_threads": torch.get_num_threads(), "bank": args.bank, "texts": len(texts)}
    for name, engine in engines.items():
        engine.run_many(texts[:10])  # warm up
        ms, cells = [], []
        for t in texts:
            start = time.perf_counter()
            cells.append(engine.run_many([t])[0].cell)
            ms.append((time.perf_counter() - start) * 1000)
        report[name] = {"median_ms": round(statistics.median(ms), 1), "p95_ms": round(sorted(ms)[int(0.95 * len(ms))], 1)}
        if name.startswith("final"):
            report[name]["same_cell_as_frozen_replay"] = f"{sum(a == b for a, b in zip(cells, saved))}/{len(texts)}"
    print(json.dumps(report, indent=1))
    (EXPERIMENTS_DIR / f"latency_{date.today():%Y%m%d}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
