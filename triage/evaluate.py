"""Train a cell model on the Gemini bank and evaluate the triage pipeline.

    python -m triage.evaluate                # report on the held-back 20% of the training bank
    python -m triage.evaluate --final        # also the Claude test bank and the tone sets
    python -m triage.evaluate --negation     # dev + the negation contrast set only

Critical recall comes first, as the plan requires. Every run is saved to experiments/ with
its data fingerprint, settings and scores so results can be reproduced.
"""

import argparse
import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from triage.models import StatusModel, make_model
from triage.pipeline import URGENCY_RANK, Settings, Triage
import triage.rules as triage_rules
from triage.rules import find_hits, load_rules
from wardgen.textbank import TEXTBANK_DIR

# TRIAGE_EXPERIMENTS overrides it where the code folder is read-only (Kaggle).
EXPERIMENTS_DIR = Path(os.environ.get("TRIAGE_EXPERIMENTS",
                                      Path(__file__).resolve().parent.parent / "experiments"))


@dataclass(frozen=True)
class Example:
    text: str
    cell: str
    slot: tuple
    tone: str | None = None
    group: str | None = None    # contrast group (test/negation): affirmed, negated, resolved
    variant: str | None = None

    @property
    def urgency(self) -> str:
        return self.cell.split("/")[1]


def load_examples(bank: str) -> list[Example]:
    examples = []
    for path in sorted((TEXTBANK_DIR / bank).glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            examples.append(Example(
                text=r["text"], cell=f"{r['category']}/{r['urgency']}",
                slot=(r["category"], r["urgency"], r["topic"], r["speaker"]), tone=r.get("tone"),
                group=r.get("group"), variant=r.get("variant"),
            ))
    return examples


def split_dev(examples: list[Example], frac: float = 0.2, seed: int = 0):
    """Holds back `frac` of every slot, so the dev set covers every topic and speaker."""
    by_slot = defaultdict(list)
    for ex in examples:
        by_slot[ex.slot].append(ex)
    rng = random.Random(seed)
    train, dev = [], []
    for slot in sorted(by_slot):
        items = by_slot[slot][:]
        rng.shuffle(items)
        k = round(len(items) * frac)
        dev += items[:k]
        train += items[k:]
    return train, dev


def evaluate(triage: Triage, examples: list[Example]) -> dict:
    texts = [ex.text for ex in examples]
    results = triage.run_many(texts)
    model_cells = [max(p, key=p.get) for p in triage.model.predict_proba(texts)]
    rule_hit = [bool(find_hits(t, triage.rules)) for t in texts]

    crit = [i for i, ex in enumerate(examples) if ex.urgency == "critical"]
    other = [i for i, ex in enumerate(examples) if ex.urgency != "critical"]
    pred_rank = [URGENCY_RANK[r.urgency] for r in results]
    true_rank = [URGENCY_RANK[ex.urgency] for ex in examples]

    def share(idx, cond):
        return round(sum(cond(i) for i in idx) / len(idx), 4) if idx else None

    per_cell = defaultdict(lambda: [0, 0])
    for ex, r in zip(examples, results):
        per_cell[ex.cell][1] += 1
        per_cell[ex.cell][0] += r.cell == ex.cell
    confusion = Counter((ex.urgency, r.urgency) for ex, r in zip(examples, results))

    return {
        "n": len(examples),
        "critical_recall": {
            "combined": share(crit, lambda i: results[i].urgency == "critical"),
            "model_only": share(crit, lambda i: model_cells[i].endswith("/critical")),
            "rules_only": share(crit, lambda i: rule_hit[i]),
        },
        "under_triage_rate": share(range(len(examples)), lambda i: pred_rank[i] < true_rank[i]),
        "over_triage_rate": share(range(len(examples)), lambda i: pred_rank[i] > true_rank[i]),
        "false_critical_rate": share(other, lambda i: results[i].urgency == "critical"),
        "interrupt": {
            "critical_interrupted": share(crit, lambda i: results[i].interrupt),
            "false_interrupt_rate": share(other, lambda i: results[i].interrupt),
        },
        "cell_accuracy": share(range(len(examples)), lambda i: results[i].cell == examples[i].cell),
        "cell_accuracy_model_only": share(range(len(examples)),
                                          lambda i: model_cells[i] == examples[i].cell),
        "urgency_accuracy": share(range(len(examples)), lambda i: pred_rank[i] == true_rank[i]),
        "urgency_confusion": {f"{t}->{p}": n for (t, p), n in sorted(confusion.items())},
        "per_cell_recall": {c: round(k / n, 4) for c, (k, n) in sorted(per_cell.items())},
        "missed_critical": [
            {"text": examples[i].text, "true": examples[i].cell, "pred": results[i].cell}
            for i in crit if results[i].urgency != "critical"
        ],
    }


CONTRASTS = ("negated", "resolved")


def evaluate_negation(triage: Triage, examples: list[Example]) -> dict[str, dict]:
    """Contrast groups: an affirmed request and its negated and resolved twins.

    Besides the usual metrics per variant, counts inversions: groups where a twin that says
    the problem is absent or over is ranked MORE urgent than the request that states it.
    """
    reports = {v: evaluate(triage, [e for e in examples if e.variant == v])
               for v in ("affirmed", *CONTRASTS)}
    results = triage.run_many([e.text for e in examples])
    rank = {(e.group, e.variant): URGENCY_RANK[r.urgency] for e, r in zip(examples, results)}
    pred = {(e.group, e.variant): r.cell for e, r in zip(examples, results)}
    text = {(e.group, e.variant): e.text for e in examples}
    groups = sorted({e.group for e in examples})
    for v in CONTRASTS:
        pairs = [g for g in groups if (g, "affirmed") in rank and (g, v) in rank]
        inverted = [g for g in pairs if rank[(g, v)] > rank[(g, "affirmed")]]
        reports[v]["inversion_rate"] = round(len(inverted) / len(pairs), 4) if pairs else None
        reports[v]["inversions"] = [
            {"group": g, "affirmed": text[(g, "affirmed")], "affirmed_pred": pred[(g, "affirmed")],
             "twin": text[(g, v)], "twin_pred": pred[(g, v)]} for g in inverted
        ]
    return reports


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def print_report(title: str, m: dict, show: int) -> None:
    cr = m["critical_recall"]
    print(f"\n== {title} ({m['n']} texts)")
    print(f"Critical recall    combined {_pct(cr['combined'])}   model only {_pct(cr['model_only'])}"
          f"   rules only {_pct(cr['rules_only'])}")
    print(f"Under-triage {_pct(m['under_triage_rate'])}   over-triage {_pct(m['over_triage_rate'])}"
          f"   non-critical flagged critical {_pct(m['false_critical_rate'])}")
    print(f"Interrupts: criticals interrupting {_pct(m['interrupt']['critical_interrupted'])}"
          f"   false interrupts {_pct(m['interrupt']['false_interrupt_rate'])}")
    print(f"Cell accuracy {_pct(m['cell_accuracy'])} (model only {_pct(m['cell_accuracy_model_only'])})"
          f"   urgency accuracy {_pct(m['urgency_accuracy'])}")
    print("Urgency (true->predicted): " + ", ".join(f"{k} {v}" for k, v in m["urgency_confusion"].items()))
    weakest = sorted(m["per_cell_recall"].items(), key=lambda kv: kv[1])[:6]
    print("Weakest cells: " + ", ".join(f"{c} {r:.0%}" for c, r in weakest))
    if "inversion_rate" in m:
        print(f"Inversions (twin ranked above its affirmed request): {_pct(m['inversion_rate'])}")
        for inv in m["inversions"][:show]:
            print(f"  {inv['affirmed_pred']}: {inv['affirmed']}  <  {inv['twin_pred']}: {inv['twin']}")
    if m["missed_critical"]:
        print(f"Missed criticals ({len(m['missed_critical'])}):")
        for miss in m["missed_critical"][:show]:
            print(f"  {miss['true']} -> {miss['pred']}: {miss['text']}")


# Every bank a replayed model may be asked about. test/negation_v2 is the second blind negation
# set: its probabilities are saved with the rest but only scored once the settings are fixed.
DUMP_BANKS = ("test/claude", "test/tone", "test/fresh", "test/negation", "test/negation_v2",
              "test/fresh_v2", "test/fresh_v3", "dev/gemini_negation", "dev/gemini_boundary")


def dump_probs(model, banks: dict[str, list[Example]], folder_name: str | None = None) -> None:
    # On Kaggle next to the experiments folder (downloaded with it); locally under data/generated.
    root = (EXPERIMENTS_DIR.parent if "TRIAGE_EXPERIMENTS" in os.environ
            else Path(__file__).resolve().parent.parent / "data" / "generated")
    folder = root / "probs" / (folder_name or model.name)  # a new name never overwrites a frozen model's replay
    folder.mkdir(parents=True, exist_ok=True)
    for bank, examples in banks.items():
        texts = list(dict.fromkeys(e.text for e in examples))
        rows = [{"text": t, "proba": {c: round(p, 6) for c, p in proba.items()}}
                for t, proba in zip(texts, model.predict_proba(texts))]
        path = folder / (bank.replace("/", "_") + ".jsonl")
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"dumped {len(rows)} texts to {path}")


def fingerprint(bank: str) -> str:
    h = hashlib.sha256()
    for path in sorted((TEXTBANK_DIR / bank).glob("*.jsonl")):
        h.update(path.read_bytes())
    return h.hexdigest()[:12]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--final", action="store_true",
                        help="also evaluate on the test banks; only once settings are fixed")
    parser.add_argument("--blind-v2", action="store_true",
                        help="also score the second blind general set, test/fresh_v2 (2026-12-15); "
                             "once, with fixed settings")
    parser.add_argument("--negation", nargs="?", const="test/negation", metavar="BANK",
                        help="also evaluate on contrast groups: test/negation (the default; blind until "
                             "2026-12-14, now where negation fixes are checked), test/negation_v2 (the "
                             "second blind set, scored once) or dev/gemini_negation")
    parser.add_argument("--with-negation-bank", action="store_true",
                        help="also train on train/gemini_negation (negated and resolved symptoms)")
    parser.add_argument("--with-boundary-bank", action="store_true",
                        help="also train on train/gemini_boundary (soon/critical pairs for vague alarm and "
                             "sudden confusion, 2026-12-16)")
    parser.add_argument("--no-rules", action="store_true",
                        help="turn the safety rules off, to see what the model does on its own")
    parser.add_argument("--plain-rules", action="store_true",
                        help="rules and protocol without the negation check (results before 2026-12-14)")
    parser.add_argument("--dump-probs", action="store_true",
                        help="save the model's cell probabilities for every dev and test text to "
                             "probs/<model>/<bank>.jsonl next to the experiments folder, for replay:")
    parser.add_argument("--veto", type=float, metavar="BELOW",
                        help="negation veto: the classifier (inside a hybrid) lowers a critical to soon "
                             "when the text says the problem is absent or over and it puts all "
                             "critical cells below BELOW")
    parser.add_argument("--status", metavar="SPEC",
                        help="with --veto: a status model (e.g. tfidf or morph:tfidf) trained on the "
                             "affirmed/negated/resolved labels of train/gemini_negation must also say the "
                             "problem is absent or over; without it the veto model's confidence decides alone")
    parser.add_argument("--status-above", type=float, default=0.5)
    parser.add_argument("--C", type=float, default=10.0)
    parser.add_argument("--model", default="tfidf", help='"tfidf" or "emb:<hugging face id>"')
    parser.add_argument("--show", type=int, default=10, help="missed criticals to print")
    parser.add_argument("--with-tone-bank", action="store_true",
                        help="also train on train/gemini_tone (calm criticals, panicky non-criticals)")
    args = parser.parse_args()
    if args.plain_rules:
        triage_rules.NEGATION_AWARE = False

    train, dev = split_dev(load_examples("train/gemini"))
    if args.with_tone_bank:
        # Training only: the dev split stays the plain bank, so dev numbers stay comparable.
        train += load_examples("train/gemini_tone")
    if args.with_negation_bank:
        train += load_examples("train/gemini_negation")
    if args.with_boundary_bank:
        train += load_examples("train/gemini_boundary")
    model = make_model(args.model, C=args.C).fit([ex.text for ex in train], [ex.cell for ex in train])
    status = None
    if args.status:
        contrast = load_examples("train/gemini_negation")
        status = StatusModel(make_model(args.status, C=args.C)).fit([e.text for e in contrast],
                                                                    [e.variant for e in contrast])
    triage = Triage(model, [] if args.no_rules else load_rules(),
                    Settings(veto_below=args.veto, status_above=args.status_above),
                    veto=getattr(model, "classifier", model), status=status)

    reports = {"dev (20% of train/gemini)": evaluate(triage, dev)}
    if (TEXTBANK_DIR / "dev" / "gemini_boundary").exists():  # where the boundary bank is checked
        reports["dev/gemini_boundary"] = evaluate(triage, load_examples("dev/gemini_boundary"))
    if args.final:
        tone = load_examples("test/tone")
        reports["test/claude"] = evaluate(triage, load_examples("test/claude"))
        reports["test/tone: calm criticals"] = evaluate(triage, [e for e in tone if e.urgency == "critical"])
        reports["test/tone: panicky non-criticals"] = evaluate(triage, [e for e in tone if e.urgency != "critical"])
        # Written by a fresh sub-agent that never saw our errors, rules or protocol: the clean test.
        if (TEXTBANK_DIR / "test" / "fresh").exists():
            fresh = load_examples("test/fresh")
            reports["test/fresh"] = evaluate(triage, fresh)
            for tone_name in ("calm", "neutral", "urgent"):
                reports[f"test/fresh: {tone_name}"] = evaluate(triage, [e for e in fresh if e.tone == tone_name])
    if args.blind_v2:
        fresh_v2 = load_examples("test/fresh_v2")
        reports["test/fresh_v2"] = evaluate(triage, fresh_v2)
        for tone_name in ("calm", "neutral", "urgent"):
            reports[f"test/fresh_v2: {tone_name}"] = evaluate(triage, [e for e in fresh_v2 if e.tone == tone_name])
    if args.negation:
        for variant, metrics in evaluate_negation(triage, load_examples(args.negation)).items():
            reports[f"{args.negation}: {variant}"] = metrics
    for title, metrics in reports.items():
        print_report(title, metrics, args.show)
    if args.dump_probs:
        dump_probs(model, {"dev": dev, **{b: load_examples(b) for b in DUMP_BANKS
                                           if (TEXTBANK_DIR / b).exists()}},
                   model.name + ("+boundary" if args.with_boundary_bank else ""))

    EXPERIMENTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    record = {
        "time": stamp, "model": model.name, "settings": {**model.settings, "tone_bank": args.with_tone_bank,
                                                     "negation_bank": args.with_negation_bank,
                                                     "boundary_bank": args.with_boundary_bank,
                                                     "rules": ("off" if args.no_rules else
                                                               "plain" if args.plain_rules else
                                                               "negation-aware"),
                                                     "veto_below": args.veto,
                                                     "status": args.status and {"model": status.name,
                                                                                "above": args.status_above}},
        "pipeline": triage.version,
        "data": {b: fingerprint(b) for b in ("train/gemini", "train/gemini_tone", "test/claude", "test/tone", "test/fresh",
                                                "test/negation", "test/negation_v2", "test/fresh_v2", "test/fresh_v3",
                                                "train/gemini_negation", "dev/gemini_negation",
                                                "train/gemini_boundary", "dev/gemini_boundary")},
        "split": {"dev_fraction": 0.2, "seed": 0, "train": len(train), "dev": len(dev)},
        "reports": reports,
    }
    suffix = (("_tone" if args.with_tone_bank else "") + ("+negbank" if args.with_negation_bank else "")
              + ("+boundary" if args.with_boundary_bank else "")
              + {None: "", "test/negation": "_neg", "test/negation_v2": "_neg2"}.get(args.negation, "_negdev")
              + ("_norules" if args.no_rules else "_plainrules" if args.plain_rules else "")
              + ("_blind2" if args.blind_v2 else "")
              + (f"_veto{args.veto}" if args.veto is not None else "")
              + (f"_status{args.status_above}" if args.veto is not None and args.status else ""))
    name = model.name if len(model.name) <= 100 else (  # Windows paths: git refuses very long names
        model.name[:80] + "-" + hashlib.sha256(model.name.encode()).hexdigest()[:8])
    out = EXPERIMENTS_DIR / f"{stamp}_{name}{suffix}.json"  # the full name is inside the record
    out.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
