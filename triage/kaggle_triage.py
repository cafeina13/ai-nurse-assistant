"""Evaluates triage models on a Kaggle T4x2, from the laptop; only small reports come back.

    python -m triage.kaggle_triage --models emb:intfloat/multilingual-e5-base,emb:BAAI/bge-m3
    python -m triage.kaggle_triage --models bert:dbmdz/bert-base-turkish-cased,hybrid-critical:bert:dbmdz/bert-base-turkish-cased

Each model runs `python -m triage.evaluate --final --with-tone-bank --model <spec>` on Kaggle
(`--eval=--negation` swaps `--final` for the negation set, so the fresh set is not scored again);
models are spread over both GPUs. The experiment records land in experiments/, like local runs.
Fine-tuned weights stay in the notebook's output (models/); only reports are downloaded.
"""

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

from voice.kaggle_job import kaggle, publish_dataset, username

REPO = Path(__file__).resolve().parent.parent
STAGE = REPO / "data" / "generated" / "kaggle" / "triage"
SLUG = "ai-nurse-triage-models"
DEFAULT_MODELS = ",".join([
    "emb:intfloat/multilingual-e5-base",
    "emb:intfloat/multilingual-e5-large",
    "emb:BAAI/bge-m3",
    "emb:trmteb/turkish-embedding-model",
])

RUN_SCRIPT = '''\
import glob, os, subprocess, sys, threading
from pathlib import Path

MODELS = {models!r}
EXTRA = {extra!r}
EVAL = {eval_flags!r}

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sentence-transformers"], check=True)
code = Path(next(glob.iglob("/kaggle/input/**/triage/evaluate.py", recursive=True))).parent.parent
gpus = len(subprocess.check_output(["nvidia-smi", "-L"], text=True).strip().splitlines())
work = Path("/kaggle/working")
env_base = {{**os.environ, "PYTHONPATH": os.pathsep.join([str(code), str(code / "data")]),
            "TRIAGE_EXPERIMENTS": str(work / "experiments"), "TRIAGE_SAVE_DIR": str(work / "models")}}

def run_queue(gpu, specs, failures):
    # Models on one GPU run one after another; the two GPUs run in parallel.
    for spec in specs:
        name = spec.replace("/", "_").replace(":", "_")
        cmd = [sys.executable, "-m", "triage.evaluate", *EVAL, "--model", spec, "--show", "0"] + EXTRA
        with open(work / f"{{name}}.log", "w") as log:
            rc = subprocess.run(cmd, cwd=work, env={{**env_base, "CUDA_VISIBLE_DEVICES": str(gpu)}},
                                stdout=log, stderr=subprocess.STDOUT).returncode
        print(f"{{spec}} on GPU {{gpu}}: exit {{rc}}", flush=True)
        if rc:
            failures.append(spec)

failures = []
threads = [threading.Thread(target=run_queue, args=(g, MODELS[g::gpus], failures)) for g in range(gpus)]
for t in threads: t.start()
for t in threads: t.join()
if failures:
    sys.exit(f"failed: {{failures}}")
'''


def stage_code() -> Path:
    folder = STAGE / "code"
    shutil.rmtree(folder, ignore_errors=True)
    ignore = shutil.ignore_patterns("__pycache__")
    for package in ("triage", "backend"):
        shutil.copytree(REPO / package, folder / package, ignore=ignore)
    shutil.copytree(REPO / "data" / "wardgen", folder / "data" / "wardgen", ignore=ignore)
    shutil.copytree(REPO / "data" / "config", folder / "data" / "config")
    if (REPO / "data" / "morph").exists():  # Zemberek analyses for morph: models (triage/morph.py)
        shutil.copytree(REPO / "data" / "morph", folder / "data" / "morph")
    for bank in ("train/gemini", "train/gemini_tone", "test/claude", "test/tone", "test/fresh",
                 "test/negation", "test/negation_v2", "test/fresh_v2", "test/fresh_v3",
                 "train/gemini_negation", "dev/gemini_negation", "train/gemini_boundary",
                 "dev/gemini_boundary"):
        if (REPO / "data" / "textbank" / bank).exists():
            shutil.copytree(REPO / "data" / "textbank" / bank, folder / "data" / "textbank" / bank)
    return folder


CODE_DATASET = "ai-nurse-triage-code"
CODE_MARKER = STAGE / "code.sha256"  # fingerprint of the last code upload
NEW_VERSION_WAIT = 90  # seconds; the status reads "ready" for the old version while a new one is processed


def fingerprint_folder(folder: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file() and p.name != "dataset-metadata.json"):
        digest.update(path.relative_to(folder).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def publish_code(user: str) -> str:
    """Uploads the code dataset only when it changed, so parallel pushes reuse one version.

    Two notebooks pushed while the shared dataset was being versioned again stayed queued for
    hours (2026-12-14), so an unchanged upload is skipped and a new one gets time to settle.
    """
    folder = stage_code()
    fingerprint = fingerprint_folder(folder)
    if CODE_MARKER.exists() and CODE_MARKER.read_text(encoding="utf-8").strip() == fingerprint:
        print(f"code unchanged since the last upload; reusing {user}/{CODE_DATASET}")
        return f"{user}/{CODE_DATASET}"
    source = publish_dataset(folder, CODE_DATASET, CODE_DATASET, user)
    print(f"waiting {NEW_VERSION_WAIT}s for Kaggle to process the new version", flush=True)
    time.sleep(NEW_VERSION_WAIT)
    CODE_MARKER.write_text(fingerprint, encoding="utf-8")
    return source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", default=DEFAULT_MODELS)
    parser.add_argument("--no-tone-bank", action="store_true")
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--eval", default="--final",
                        help='flags for triage.evaluate, comma-separated, e.g. "--negation"')
    parser.add_argument("--slug", default=SLUG,
                        help="notebook name; a second name lets two jobs run at once (one push "
                             "to a running notebook would cancel it)")
    args = parser.parse_args()

    user = username()
    slug = args.slug.replace("_", "-")  # Kaggle's own id rule
    kernel_ref = f"{user}/{slug}"
    results = REPO / "data" / "generated" / ("triage_models" if slug == SLUG else slug)
    if not args.download_only:
        source = publish_code(user)
        kernel = STAGE / ("kernel" if slug == SLUG else f"kernel-{slug}")
        kernel.mkdir(parents=True, exist_ok=True)
        extra = [] if args.no_tone_bank else ["--with-tone-bank"]
        (kernel / "run.py").write_text(RUN_SCRIPT.format(models=args.models.split(","), extra=extra,
                                                          eval_flags=args.eval.split(",")),
                                       encoding="utf-8")
        (kernel / "kernel-metadata.json").write_text(json.dumps({
            "id": kernel_ref, "title": slug, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": "true", "enable_gpu": "true",
            "enable_internet": "true", "machine_shape": "NvidiaTeslaT4", "dataset_sources": [source],
            "competition_sources": [], "kernel_sources": [], "model_sources": [],
        }, indent=1), encoding="utf-8")
        result = kaggle("kernels", "push", "-p", str(kernel), "--accelerator", "NvidiaTeslaT4", check=False)
        print(result.stdout.strip() or result.stderr.strip())
        if result.returncode != 0:
            sys.exit(1)
        while True:
            check = kaggle("kernels", "status", kernel_ref, check=False)
            if check.returncode != 0:  # never poll forever on a notebook that cannot be found
                sys.exit(f"status check failed: {check.stderr.strip() or check.stdout.strip()}")
            status = check.stdout.strip()
            print(time.strftime("%H:%M:%S"), status, flush=True)
            if any(word in status.lower() for word in ("complete", "error", "cancel")):
                break
            time.sleep(60)

    results.mkdir(parents=True, exist_ok=True)
    result = kaggle("kernels", "output", kernel_ref, "-p", str(results), "-o",
                    "--file-pattern", r"\.(json|jsonl|log)$", "--page-size", "200", check=False)  # default page: 20 files
    print(result.stdout.strip()[-1500:] or result.stderr.strip())
    copied = 0
    for path in results.rglob("*.json"):
        if path.parent.name == "experiments" or path.name.startswith("2"):
            target = REPO / "experiments" / path.name
            if not target.exists():
                shutil.copy2(path, target)
                copied += 1
    for folder in results.rglob("probs"):  # evaluate --dump-probs: cell probabilities for replay:
        for model_dir in folder.iterdir():
            shutil.copytree(model_dir, REPO / "data" / "generated" / "probs" / model_dir.name, dirs_exist_ok=True)
            print(f"probabilities for replay: data/generated/probs/{model_dir.name}")
    print(f"Results in {results}; {copied} experiment record(s) copied to experiments/")


if __name__ == "__main__":
    main()
