"""Cell probabilities of the frozen BERTurk models for a new test bank, without retraining.

    python -m triage.kaggle_frozen --banks test/fresh_v3

Engines A and B (docs/results.md 2.9) replay probabilities saved by the Kaggle notebook
ai-nurse-triage-final (2026-12-15). Retraining for a new bank would give slightly different
weights, so this job attaches that notebook's output (its models/ folder), loads the saved
weights and only predicts. It also recomputes test/fresh_v2 as a check: those probabilities must
match the saved replay files, or the weights are not the frozen ones and the job's output is
not used. Results land in data/generated/probs/<model>/ next to the earlier banks.
"""

import argparse
import json
import sys
import time
from pathlib import Path

from triage.kaggle_triage import STAGE, publish_code
from voice.kaggle_job import kaggle, username

REPO = Path(__file__).resolve().parent.parent
SLUG = "ai-nurse-triage-frozen"
FROZEN_NOTEBOOK = "ai-nurse-triage-final"
# saved weights folder -> replay folder (the 128k model reads text plus Zemberek tags)
MODELS = {"bert-bert-base-turkish-uncased-e4-lr3e-05": ("bert-bert-base-turkish-uncased-e4-lr3e-05", False),
          "bert-bert-base-turkish-128k-cased-e4-lr3e-05": ("morph(bert-bert-base-turkish-128k-cased-e4-lr3e-05)", True)}
CHECK_BANK = "test/fresh_v2"

RUN_SCRIPT = '''\
import glob, json, os, sys
from pathlib import Path

MODELS = {models!r}
BANKS = {banks!r}
code = Path(next(glob.iglob("/kaggle/input/**/triage/evaluate.py", recursive=True))).parent.parent
sys.path[:0] = [str(code), str(code / "data")]
os.chdir(code)
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from triage.evaluate import load_examples
from triage.models import BertModel, MorphModel

# The classes, in the order fit() gave them: every cell of the training banks, sorted.
cells = sorted({{e.cell for b in ("train/gemini", "train/gemini_tone", "train/gemini_negation") for e in load_examples(b)}})
work = Path("/kaggle/working")
for saved, (replay_name, morph) in MODELS.items():
    folder = Path(next(glob.iglob(f"/kaggle/input/**/models/{{saved}}/config.json", recursive=True))).parent
    bert = BertModel("dbmdz/" + saved.split("-", 1)[1].rsplit("-e4", 1)[0], device="cuda")
    bert.tokenizer = AutoTokenizer.from_pretrained(folder)
    bert.model = AutoModelForSequenceClassification.from_pretrained(folder).to("cuda").eval()
    assert bert.model.config.num_labels == len(cells), (bert.model.config.num_labels, len(cells))
    bert.classes = cells
    model = MorphModel(bert) if morph else bert
    out = work / "probs" / replay_name
    out.mkdir(parents=True, exist_ok=True)
    for bank in BANKS:
        texts = list(dict.fromkeys(e.text for e in load_examples(bank)))
        rows = [{{"text": t, "proba": {{c: round(p, 6) for c, p in proba.items()}}}}
                for t, proba in zip(texts, model.predict_proba(texts))]
        (out / (bank.replace("/", "_") + ".jsonl")).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\\n" for r in rows), encoding="utf-8")
        print(replay_name, bank, len(rows), flush=True)
'''


def check_against_replay(results: Path) -> float:
    """Largest difference between recomputed and saved CHECK_BANK probabilities."""
    worst = 0.0
    name = CHECK_BANK.replace("/", "_") + ".jsonl"
    for replay_name, _ in MODELS.values():
        new = [json.loads(line) for line in (results / "probs" / replay_name / name).read_text(encoding="utf-8").splitlines()]
        old = {r["text"]: r["proba"] for r in map(json.loads, (REPO / "data" / "generated" / "probs" / replay_name / name)
                                                   .read_text(encoding="utf-8").splitlines())}
        assert len(new) == len(old) and all(r["text"] in old for r in new), f"{replay_name}: texts differ"
        diff = max(abs(p - old[r["text"]][c]) for r in new for c, p in r["proba"].items())
        argmax_same = all(max(r["proba"], key=r["proba"].get) == max(old[r["text"]], key=old[r["text"]].get) for r in new)
        print(f"{replay_name}: max |p - saved p| on {CHECK_BANK} = {diff:.2e}, same top cell on every text: {argmax_same}")
        worst = max(worst, diff)
    return worst


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--banks", default="test/fresh_v3", help="comma-separated test banks")
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--tolerance", type=float, default=1e-2,
                        help="largest allowed difference to the saved replay (GPU half precision is not bit-exact)")
    args = parser.parse_args()
    banks = [CHECK_BANK, *args.banks.split(",")]
    user = username()
    kernel_ref = f"{user}/{SLUG}"
    results = REPO / "data" / "generated" / SLUG
    if not args.download_only:
        source = publish_code(user)
        kernel = STAGE / f"kernel-{SLUG}"
        kernel.mkdir(parents=True, exist_ok=True)
        (kernel / "run.py").write_text(RUN_SCRIPT.format(models=MODELS, banks=banks), encoding="utf-8")
        (kernel / "kernel-metadata.json").write_text(json.dumps({
            "id": kernel_ref, "title": SLUG, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": "true", "enable_gpu": "true",
            "enable_internet": "true", "machine_shape": "NvidiaTeslaT4", "dataset_sources": [source],
            "competition_sources": [], "kernel_sources": [f"{user}/{FROZEN_NOTEBOOK}"], "model_sources": [],
        }, indent=1), encoding="utf-8")
        result = kaggle("kernels", "push", "-p", str(kernel), "--accelerator", "NvidiaTeslaT4", check=False)
        print(result.stdout.strip() or result.stderr.strip())
        if result.returncode != 0:
            sys.exit(1)
        while True:
            check = kaggle("kernels", "status", kernel_ref, check=False)
            if check.returncode != 0:
                sys.exit(f"status check failed: {check.stderr.strip() or check.stdout.strip()}")
            status = check.stdout.strip()
            print(time.strftime("%H:%M:%S"), status, flush=True)
            if any(word in status.lower() for word in ("complete", "error", "cancel")):
                break
            time.sleep(60)
    results.mkdir(parents=True, exist_ok=True)
    result = kaggle("kernels", "output", kernel_ref, "-p", str(results), "-o",
                    "--file-pattern", r"\.(jsonl|log)$", "--page-size", "200", check=False)
    print(result.stdout.strip()[-800:] or result.stderr.strip())
    worst = check_against_replay(results)
    if worst > args.tolerance:
        sys.exit(f"recomputed {CHECK_BANK} differs from the saved replay by {worst:.2e}: not the frozen weights")
    import shutil
    for replay_name, _ in MODELS.values():
        for bank in args.banks.split(","):
            name = bank.replace("/", "_") + ".jsonl"
            shutil.copy2(results / "probs" / replay_name / name, REPO / "data" / "generated" / "probs" / replay_name / name)
            print(f"probabilities for replay: data/generated/probs/{replay_name}/{name}")


if __name__ == "__main__":
    main()
