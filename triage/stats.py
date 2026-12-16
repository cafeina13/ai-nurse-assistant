"""Uncertainty and safety numbers for the frozen engines, from saved probabilities (no GPU).

    python -m triage.stats            # writes experiments/stats_<date>.json and prints a summary

Replays the two frozen settings (A, B) and the older TF-IDF hybrid on the general and negation
test sets, text by text, and reports for each:
  - critical recall, false criticals, under-triage, criticals that ring, false interrupts;
  - 95% intervals two ways: Wilson (texts independent) and a bootstrap that resamples whole
    slots (the three tones of one fresh slot, or the three variants of one negation group,
    are not independent);
  - the same with the negation veto switched off, to show what the veto costs and gains;
  - on the negation sets, negated -> critical also for the groups whose affirmed request is
    critical (64 of 116).
  - the bootstrap of the drop from the first to the second fresh set for A, B and A without the
    veto, every engine's missed criticals, and for the final engine (A as frozen, with the veto) on
    the development set only how the ring cutoff (Settings.interrupt_above) trades criticals that
    ring against false interrupts.
Nothing here tunes anything: settings are the frozen ones from docs/results.md 2.9.
"""

import json
import math
import random
from collections import defaultdict
from datetime import date

from triage.evaluate import EXPERIMENTS_DIR, load_examples, split_dev
from triage.models import StatusModel, make_model
from triage.pipeline import URGENCY_RANK, Settings, Triage

MAIN = "A"  # the final engine: setting A as frozen before blind scoring, veto on
RING_CUTOFFS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
import triage.rules as triage_rules
from triage.rules import load_rules
from wardgen.textbank import TEXTBANK_DIR

PROBS = "data/generated/probs"
UNCASED = f"replay:{PROBS}/bert-bert-base-turkish-uncased-e4-lr3e-05"
MORPH128K = f"replay:{PROBS}/morph(bert-bert-base-turkish-128k-cased-e4-lr3e-05)"
# name: (model spec, veto below, tone bank, negation bank, negation-aware rules)
ENGINES = {
    "A": (f"hybrid-critical:{UNCASED}", 0.3, True, True, True),
    "B": (f"hybrid-critical:ens:{UNCASED}+{MORPH128K}", 0.5, True, True, True),
    "TF-IDF hybrid": ("hybrid-critical:tfidf", None, True, True, True),
    "TF-IDF hybrid, before negation work": ("hybrid-critical:tfidf", None, True, False, False),
}
GENERAL = ("test/fresh", "test/fresh_v2", "test/fresh_v3")  # fresh_v3: third blind set, 2026-12-16
NEGATION = ("test/negation", "test/negation_v2")
REPS = 10_000


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (round(centre - half, 4), round(centre + half, 4))


def cluster_ids(bank: str) -> list[str]:
    """Slot (fresh sets) or contrast group (negation sets) of every text, in load_examples order."""
    ids = []
    for path in sorted((TEXTBANK_DIR / bank).glob("*.jsonl")):
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            r = json.loads(line)
            # The first fresh set has no slot ids: its texts come as calm, neutral, urgent per slot.
            ids.append(f"{path.stem}:{r.get('group') or r.get('slot') or i // 3}")
    return ids


def bootstrap(rows: list[tuple[str, int, int]], seed: int = 0) -> tuple[float, float]:
    """Percentile interval of sum(k)/sum(n), resampling clusters: rows are (cluster, k, n)."""
    by = defaultdict(lambda: [0, 0])
    for c, k, n in rows:
        by[c][0] += k
        by[c][1] += n
    groups = [tuple(v) for v in by.values() if v[1]]
    if not groups:
        return (math.nan, math.nan)
    rng = random.Random(seed)
    stats = []
    for _ in range(REPS):
        sample = [groups[rng.randrange(len(groups))] for _ in groups]
        stats.append(sum(k for k, _ in sample) / sum(n for _, n in sample))
    stats.sort()
    return (round(stats[int(0.025 * REPS)], 4), round(stats[int(0.975 * REPS) - 1], 4))


def rate(rows: list[tuple[str, bool]]) -> dict:
    """rows: (cluster, hit) for the texts in the denominator."""
    k, n = sum(h for _, h in rows), len(rows)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "wilson": wilson(k, n),
            "slot_bootstrap": bootstrap([(c, int(h), 1) for c, h in rows])}


def build(spec, veto, tone, negbank, aware, boundary=False) -> Triage:
    triage_rules.NEGATION_AWARE = aware
    train, _ = split_dev(load_examples("train/gemini"))
    if tone:
        train += load_examples("train/gemini_tone")
    if negbank:
        train += load_examples("train/gemini_negation")
    if boundary:  # soon/critical pairs for vague alarm and sudden confusion (2026-12-16)
        train += load_examples("train/gemini_boundary")
    model = make_model(spec).fit([e.text for e in train], [e.cell for e in train])
    status = None
    if veto is not None:
        contrast = load_examples("train/gemini_negation")
        status = StatusModel(make_model("tfidf")).fit([e.text for e in contrast], [e.variant for e in contrast])
    return Triage(model, load_rules(), Settings(veto_below=veto), veto=getattr(model, "classifier", model),
                  status=status)


def general(triage: Triage, bank: str) -> dict:
    ex, ids = load_examples(bank), cluster_ids(bank)
    res = triage.run_many([e.text for e in ex])
    crit = [(c, r) for e, c, r in zip(ex, ids, res) if e.urgency == "critical"]
    other = [(c, r) for e, c, r in zip(ex, ids, res) if e.urgency != "critical"]
    return {
        "critical_recall": rate([(c, r.urgency == "critical") for c, r in crit]),
        "criticals_ringing": rate([(c, r.interrupt) for c, r in crit]),
        "criticals_on_top_silent": rate([(c, r.urgency == "critical" and not r.interrupt) for c, r in crit]),
        "false_critical": rate([(c, r.urgency == "critical") for c, r in other]),
        "false_interrupt": rate([(c, r.interrupt) for c, r in other]),
        "under_triage": rate([(c, URGENCY_RANK[r.urgency] < URGENCY_RANK[e.urgency])
                              for e, c, r in zip(ex, ids, res)]),
        "missed": [{"text": e.text, "true": e.cell, "pred": r.cell}
                   for e, r in zip(ex, res) if e.urgency == "critical" and r.urgency != "critical"],
    }


def negation(triage: Triage, bank: str) -> dict:
    ex, ids = load_examples(bank), cluster_ids(bank)
    res = triage.run_many([e.text for e in ex])
    affirmed_critical = {e.group for e in ex if e.variant == "affirmed" and e.urgency == "critical"}
    out = {"affirmed_recall": rate([(c, r.urgency == "critical") for e, c, r in zip(ex, ids, res)
                                    if e.variant == "affirmed" and e.urgency == "critical"])}
    for v in ("negated", "resolved"):
        rows = [(e, c, r) for e, c, r in zip(ex, ids, res) if e.variant == v and e.urgency != "critical"]
        out[f"{v}_to_critical"] = rate([(c, r.urgency == "critical") for _, c, r in rows])
        out[f"{v}_to_critical_in_critical_groups"] = rate(
            [(c, r.urgency == "critical") for e, c, r in rows if e.group in affirmed_critical])
        out[f"{v}_labelled_critical_by_design"] = sum(
            1 for e in ex if e.variant == v and e.urgency == "critical")
        rank = {(e.group, e.variant): URGENCY_RANK[r.urgency] for e, r in zip(ex, res)}
        groups = sorted({e.group for e in ex if (e.group, "affirmed") in rank and (e.group, v) in rank})
        out[f"{v}_inversions"] = sum(rank[(g, v)] > rank[(g, "affirmed")] for g in groups) / len(groups)
    return out


def ring_sweep(triage: Triage) -> dict:
    """Development set only: criticals that ring, sit silent on top, and false interrupts per cutoff."""
    _, dev = split_dev(load_examples("train/gemini"))
    saved, out = triage.settings, {}
    for cut in RING_CUTOFFS:
        triage.settings = Settings(interrupt_above=cut, veto_below=saved.veto_below,
                                   status_above=saved.status_above)
        res = triage.run_many([e.text for e in dev])
        crit = [r for e, r in zip(dev, res) if e.urgency == "critical"]
        other = [r for e, r in zip(dev, res) if e.urgency != "critical"]
        out[str(cut)] = {"ring": round(sum(r.interrupt for r in crit) / len(crit), 4),
                         "silent_on_top": round(sum(r.urgency == "critical" and not r.interrupt
                                                    for r in crit) / len(crit), 4),
                         "false_interrupt": round(sum(r.interrupt for r in other) / len(other), 4)}
    triage.settings = saved
    return out


def main() -> None:
    report = {}
    for name, (spec, veto, tone, negbank, aware) in ENGINES.items():
        variants = {name: veto} if veto is None else {name: veto, f"{name} without veto": None}
        for label, v in variants.items():
            triage = build(spec, v, tone, negbank, aware)
            report[label] = {"model": triage.version,
                             **{b: general(triage, b) for b in GENERAL},
                             **{b: negation(triage, b) for b in NEGATION}}
            print(f"done: {label}")
    # Is the drop from the first to the second fresh set more than chance? Bootstrap the difference.
    for label, (name, veto) in {"A": ("A", 0.3), "B": ("B", 0.5), "A without veto": ("A", None)}.items():
        spec, _, tone, negbank, aware = ENGINES[name]
        triage = build(spec, veto, tone, negbank, aware)
        if label == MAIN:
            report[label]["ring_cutoff_on_dev"] = ring_sweep(triage)
        draws, sets = [], []
        for bank in GENERAL:
            ex, ids = load_examples(bank), cluster_ids(bank)
            res = triage.run_many([e.text for e in ex])
            by = defaultdict(lambda: [0, 0])
            for e, c, r in zip(ex, ids, res):
                if e.urgency == "critical":
                    by[c][0] += r.urgency == "critical"
                    by[c][1] += 1
            sets.append([tuple(v) for v in by.values()])
        rng = random.Random(1)
        for _ in range(REPS):
            a = [sets[0][rng.randrange(len(sets[0]))] for _ in sets[0]]
            b = [sets[1][rng.randrange(len(sets[1]))] for _ in sets[1]]
            draws.append(sum(k for k, _ in a) / sum(n for _, n in a) - sum(k for k, _ in b) / sum(n for _, n in b))
        draws.sort()
        report[label]["recall_drop_fresh_to_fresh2"] = {
            "slot_bootstrap_95": (round(draws[int(0.025 * REPS)], 4), round(draws[int(0.975 * REPS) - 1], 4)),
            "share_of_draws_at_or_below_zero": round(sum(d <= 0 for d in draws) / REPS, 4),
            "critical_slots": [len(s) for s in sets]}
    triage_rules.NEGATION_AWARE = True
    EXPERIMENTS_DIR.mkdir(exist_ok=True)
    out = EXPERIMENTS_DIR / f"stats_{date.today():%Y%m%d}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    def fmt(m):
        lo, hi = m["slot_bootstrap"]
        w = m["wilson"]
        return f"{m['rate']:.1%} ({m['k']}/{m['n']}; Wilson {w[0]:.1%}-{w[1]:.1%}; slots {lo:.1%}-{hi:.1%})"

    for label, r in report.items():
        print(f"\n== {label}")
        for b in GENERAL:
            g = r[b]
            print(f" {b}: recall {fmt(g['critical_recall'])}")
            print(f"   false crit {fmt(g['false_critical'])}; under-triage {g['under_triage']['rate']:.1%}; "
                  f"criticals ringing {g['criticals_ringing']['rate']:.1%}, on top silent "
                  f"{g['criticals_on_top_silent']['rate']:.1%}; false interrupts {g['false_interrupt']['rate']:.1%}")
        for b in NEGATION:
            if b in r:
                n = r[b]
                print(f" {b}: affirmed recall {fmt(n['affirmed_recall'])}")
                print(f"   negated {fmt(n['negated_to_critical'])}; in critical groups "
                      f"{n['negated_to_critical_in_critical_groups']['rate']:.1%} "
                      f"({n['negated_to_critical_in_critical_groups']['k']}/{n['negated_to_critical_in_critical_groups']['n']})")
                print(f"   resolved {fmt(n['resolved_to_critical'])} (+{n['resolved_labelled_critical_by_design']} "
                      f"labelled critical by design)")
        if "recall_drop_fresh_to_fresh2" in r:
            print(" drop fresh -> fresh 2:", r["recall_drop_fresh_to_fresh2"])
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
