"""Intervals for the LLM opponents, the same measures and slot/group bootstrap as triage.stats.

    python -m compare.opponent_stats data/generated/compare_opponents

Writes experiments/opponents_<date>.json. Answers are matched to slots and contrast groups by
their order inside each bank, which is the order run_competitors read them in.
"""

import argparse
import json
from collections import defaultdict
from datetime import date
from pathlib import Path

from compare.report import JSON_ENGINES, llama_cell
from triage.evaluate import EXPERIMENTS_DIR
from triage.stats import cluster_ids, rate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    report = {}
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
                out[bank] = {
                    "critical_recall": rate([(c, p == "critical") for r, c, p in zip(rows, ids, pred) if r["urgency"] == "critical"]),
                    "false_critical": rate([(c, p == "critical") for r, c, p in zip(rows, ids, pred) if r["urgency"] != "critical"]),
                    "critical_recall_calm": rate([(c, p == "critical") for r, c, p in zip(rows, ids, pred)
                                                  if r["urgency"] == "critical" and r.get("tone") == "calm"]),
                }
        report[label] = out
    EXPERIMENTS_DIR.mkdir(exist_ok=True)
    target = EXPERIMENTS_DIR / f"opponents_{date.today():%Y%m%d}.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    for label, banks in report.items():
        print(label)
        for bank, measures in banks.items():
            for m, v in measures.items():
                lo, hi = v["slot_bootstrap"]
                print(f"  {bank:<18} {m:<36} {v['rate']:.1%} ({v['k']}/{v['n']}; slots {lo:.1%}-{hi:.1%})")
    print(f"Saved {target}")


if __name__ == "__main__":
    main()
