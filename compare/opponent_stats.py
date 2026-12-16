"""Intervals for the LLM opponents, the same measures and slot/group bootstrap as triage.stats.

    python -m compare.opponent_stats data/generated/compare_opponents
    python -m compare.opponent_stats data/generated/compare_fresh3 --name opponents_fresh3

Writes experiments/<name>_<date>.json (an existing record is never overwritten). Answers are matched to slots and contrast groups by
their order inside each bank, which is the order run_competitors read them in.
"""

import argparse
import json
from collections import defaultdict
from datetime import date
from pathlib import Path

from compare.report import JSON_ENGINES, llama_cell
from triage.evaluate import EXPERIMENTS_DIR, load_examples
from triage.stats import ENGINES, REPS, build, cluster_ids, rate


def paired_gap(bank: str, opponent: list[str | None], ours: list[str]) -> dict:
    """Our final engine minus the opponent, on the same resampled slots: critical recall and false
    criticals, with a 95% slot-bootstrap interval of each difference (paired, so tighter than
    comparing two separate intervals)."""
    import random
    ex, ids = load_examples(bank), cluster_ids(bank)
    out = {}
    for measure, keep in (("critical_recall", lambda e: e.urgency == "critical"),
                          ("false_critical", lambda e: e.urgency != "critical")):
        by = defaultdict(lambda: [0, 0, 0])
        for e, c, o, m in zip(ex, ids, opponent, ours):
            if keep(e):
                by[c][0] += m == "critical"
                by[c][1] += o == "critical"
                by[c][2] += 1
        slots = list(by.values())
        rng, draws = random.Random(0), []
        for _ in range(REPS):
            pick = [slots[rng.randrange(len(slots))] for _ in slots]
            n = sum(x[2] for x in pick)
            draws.append((sum(x[0] for x in pick) - sum(x[1] for x in pick)) / n)
        draws.sort()
        n = sum(x[2] for x in slots)
        out[measure] = {"ours_minus_opponent": round((sum(x[0] for x in slots) - sum(x[1] for x in slots)) / n, 4),
                        "slot_bootstrap_95": (round(draws[int(0.025 * REPS)], 4), round(draws[int(0.975 * REPS) - 1], 4))}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", type=Path)
    parser.add_argument("--name", default="opponents", help="record name in experiments/")
    args = parser.parse_args()
    report, final = {}, None
    for name, label in JSON_ENGINES.items():
        path = args.results / f"{name}.jsonl"
        if not path.exists():
            continue
        by_bank = defaultdict(list)
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            by_bank[row["bank"]].append(row)
        out = {}
        for bank, rows in by_bank.items():
            ids = cluster_ids(bank)
            assert len(ids) == len(rows), (bank, len(ids), len(rows))
            pred = [llama_cell(r["raw"])[1] for r in rows]
            if rows[0].get("variant"):
                critical_groups = {r["group"] for r in rows if r["variant"] == "affirmed" and r["urgency"] == "critical"}
                out[bank] = {"affirmed_recall": rate([(c, p == "critical") for r, c, p in zip(rows, ids, pred)
                                                      if r["variant"] == "affirmed" and r["urgency"] == "critical"])}
                for v in ("negated", "resolved"):
                    sel = [(r, c, p) for r, c, p in zip(rows, ids, pred) if r["variant"] == v and r["urgency"] != "critical"]
                    out[bank][f"{v}_to_critical"] = rate([(c, p == "critical") for _, c, p in sel])
                    out[bank][f"{v}_to_critical_in_critical_groups"] = rate(
                        [(c, p == "critical") for r, c, p in sel if r["group"] in critical_groups])
            else:
                if final is None:
                    final = build(*ENGINES["A"])
                texts = [e.text for e in load_examples(bank)]
                assert texts == [r["text"] for r in rows], bank
                ours = [r.urgency for r in final.run_many(texts)]
                out[f"{bank} final engine minus opponent"] = paired_gap(bank, pred, ours)
                out[bank] = {
                    "critical_recall": rate([(c, p == "critical") for r, c, p in zip(rows, ids, pred) if r["urgency"] == "critical"]),
                    "false_critical": rate([(c, p == "critical") for r, c, p in zip(rows, ids, pred) if r["urgency"] != "critical"]),
                    "critical_recall_calm": rate([(c, p == "critical") for r, c, p in zip(rows, ids, pred)
                                                  if r["urgency"] == "critical" and r.get("tone") == "calm"]),
                }
        report[label] = out
    EXPERIMENTS_DIR.mkdir(exist_ok=True)
    target = EXPERIMENTS_DIR / f"{args.name}_{date.today():%Y%m%d}.json"
    if target.exists():
        raise SystemExit(f"{target} exists; pick another --name")
    target.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    for label, banks in report.items():
        print(label)
        for bank, measures in banks.items():
            for m, v in measures.items():
                if "ours_minus_opponent" in v:
                    lo, hi = v["slot_bootstrap_95"]
                    print(f"  {bank:<18} {m:<36} {v['ours_minus_opponent']:+.1%} (paired slots {lo:+.1%} to {hi:+.1%})")
                    continue
                lo, hi = v["slot_bootstrap"]
                print(f"  {bank:<18} {m:<36} {v['rate']:.1%} ({v['k']}/{v['n']}; slots {lo:.1%}-{hi:.1%})")
    print(f"Saved {target}")


if __name__ == "__main__":
    main()
