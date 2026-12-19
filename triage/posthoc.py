"""After-the-fact diagnostics of the final engine, from saved probabilities (no GPU, nothing tuned).

    python -m triage.posthoc            # writes experiments/posthoc_<date>.json and prints a summary

Asked for by a review of the paper (2026-12-20), after every set here had been scored, so none of
these numbers is a blind result and the final engine (A, docs/results.md 2.9) does not change:
  - cutoff curve: what if a request also counted as critical when the classifier gives all critical
    cells together at least CUT, whatever the rest of the engine says;
  - ablations: the two classifiers with and without the protocol and the safety rules (veto off);
  - what the safety rules do to ringing in the final engine, and what they catch alone on dev;
  - the final engine against the first one on the same resampled slots.
"""

import json
import random
from collections import defaultdict
from datetime import date

import triage.rules as triage_rules
from triage.evaluate import EXPERIMENTS_DIR, load_examples, split_dev
from triage.pipeline import Settings, Triage
from triage.stats import ENGINES, REPS, build, cluster_ids

CUTS = (None, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1, 0.07, 0.05, 0.03)
SETS = ("test/fresh", "test/fresh_v2", "test/fresh_v3")
NEG = "test/negation_v2"


def share(hits: list[bool]) -> float:
    return round(sum(hits) / len(hits), 4)


def rates(examples, critical: list[bool]) -> dict:
    return {"recall": share([c for e, c in zip(examples, critical) if e.urgency == "critical"]),
            "false_critical": share([c for e, c in zip(examples, critical) if e.urgency != "critical"])}


def run(triage: Triage, examples) -> list[bool]:
    return [r.urgency == "critical" for r in triage.run_many([e.text for e in examples])]


def paired(bank: str, examples, ours: list[bool], theirs: list[bool], critical: bool) -> dict:
    """Difference in the share ranked critical, ours minus theirs, resampling whole slots."""
    by = defaultdict(lambda: [0, 0])
    for e, c, a, b in zip(examples, cluster_ids(bank), ours, theirs):
        if (e.urgency == "critical") == critical:
            by[c][0] += a - b
            by[c][1] += 1
    groups, rng, draws = list(by.values()), random.Random(0), []
    for _ in range(REPS):
        s = [groups[rng.randrange(len(groups))] for _ in groups]
        draws.append(sum(k for k, _ in s) / sum(n for _, n in s))
    draws.sort()
    return {"difference": round(sum(k for k, _ in groups) / sum(n for _, n in groups), 4),
            "slot_bootstrap_95": (round(draws[int(0.025 * REPS)], 4), round(draws[int(0.975 * REPS) - 1], 4))}


def main() -> None:
    banks = {"dev": split_dev(load_examples("train/gemini"))[1], **{b: load_examples(b) for b in (*SETS, NEG)}}
    final = build(*ENGINES["A"])
    base = {b: run(final, ex) for b, ex in banks.items()}
    p_critical = {b: [sum(p for cell, p in proba.items() if cell.endswith("/critical"))
                      for proba in final.veto.predict_proba([e.text for e in ex])] for b, ex in banks.items()}
    curve = []
    for cut in CUTS:
        row = {"cut": cut}
        for b, ex in banks.items():
            hit = [x or (cut is not None and p >= cut) for x, p in zip(base[b], p_critical[b])]
            row[b] = ({v: share([h for h, e in zip(hit, ex) if e.variant == v]) for v in ("negated", "resolved")}
                      if b == NEG else rates(ex, hit))
        curve.append(row)
        print(cut, row)

    spec, _, tone, negbank, aware = ENGINES["A"]
    ablations = {}
    for name, classifier in (("BERTurk", spec.split("hybrid-critical:", 1)[1]), ("TF-IDF", "tfidf")):
        for protocol in (False, True):
            engine = build(("hybrid-critical:" if protocol else "") + classifier, None, tone, negbank, aware)
            for rules in (False, True):
                used = engine if rules else Triage(engine.model, [], Settings())
                label = name + (" + protocol" if protocol else "") + (" + rules" if rules else "")
                ablations[label] = {b: rates(banks[b], run(used, banks[b])) for b in SETS}
                print(label, ablations[label])

    final = build(*ENGINES["A"])
    no_rules = Triage(final.model, [], final.settings, veto=final.veto, status=final.status)
    ringing = {}
    for label, engine in (("final engine", final), ("final engine, no rules", no_rules)):
        ringing[label] = {}
        for b in SETS:
            res = engine.run_many([e.text for e in banks[b]])
            ringing[label][b] = {
                "criticals_ringing": share([r.interrupt for r, e in zip(res, banks[b]) if e.urgency == "critical"]),
                "false_interrupt": share([r.interrupt for r, e in zip(res, banks[b]) if e.urgency != "critical"])}
        print(label, ringing[label])
    rules_alone = rates(banks["dev"], [bool(triage_rules.find_hits(e.text, final.rules)) for e in banks["dev"]])
    print("rules alone on dev", rules_alone)

    first = build(*ENGINES["TF-IDF hybrid"])
    against_first = {}
    for b in SETS:
        theirs = run(first, banks[b])
        against_first[b] = {"recall": paired(b, banks[b], base[b], theirs, True),
                            "false_critical": paired(b, banks[b], base[b], theirs, False)}
        print("final minus first", b, against_first[b])
    triage_rules.NEGATION_AWARE = True

    out = EXPERIMENTS_DIR / f"posthoc_{date.today():%Y%m%d}.json"
    out.write_text(json.dumps({"note": "after the fact, not blind", "cutoff_curve": curve, "ablations_veto_off": ablations,
                               "ringing_with_and_without_rules": ringing, "rules_alone_dev": rules_alone,
                               "final_minus_first": against_first}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
