"""Turkish morphology for the classifiers: what each word is and how it is inflected.

Zemberek (zemberek-python) first normalizes informal typing ("daralmiyo" -> "daralmıyor"),
then analyzes every word: "nefesim daralmıyor" -> "nefes noun p1sg | daralmak verb neg prog1 a3sg",
"nefes alamıyorum" -> "... almak verb unable prog1 a1sg". The tags go into the model input next
to the words (see MorphModel), so the model learns from both together: negation ("neg") and
inability ("unable") are told apart by grammar, for every verb, with no word list.

Zemberek needs numpy < 2, so it runs once, in its own environment, and writes a cache that
the models read:

    uv run --no-project --python 3.12 --with zemberek-python --with "setuptools<70" --with "numpy<2" python triage/morph.py

Only the cache is needed for training and evaluation (also on Kaggle).
"""

import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CACHE = REPO / "data" / "morph" / "zemberek.jsonl"
_STRETCHED = re.compile(r"(\w)\1{2,}")  # "alamıyorummm", "çoook": three or more of a letter -> one

_cache: dict[str, str] | None = None


def tags(text: str) -> str:
    """The cached analysis of a text; a text that was never analyzed is an error."""
    global _cache
    if _cache is None:
        _cache = {}
        if CACHE.exists():
            for line in CACHE.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                _cache[row["text"]] = row["morph"]
    if text not in _cache:
        raise KeyError(f"no morphology for {text!r}; rebuild the cache (python triage/morph.py)")
    return _cache[text]


def _word_tags(analysis) -> str:
    item = analysis.item
    if item.lemma == "UNK":
        return analysis.surface_form() if hasattr(analysis, "surface_form") else "unk"
    morphemes = [m.morpheme.id_.lower() for m in analysis.morpheme_data_list]
    return " ".join([item.lemma.lower(), *morphemes])


def analyze_all(texts: list[str]) -> dict[str, str]:
    from zemberek import TurkishMorphology, TurkishSentenceNormalizer

    morphology = TurkishMorphology.create_with_defaults()
    normalizer = TurkishSentenceNormalizer(morphology)
    out = {}
    for i, text in enumerate(texts):
        squashed = _STRETCHED.sub(r"\1", text)
        try:
            normalized = normalizer.normalize(squashed)
        except Exception:  # the normalizer fails on a few odd strings; analyze them as typed
            normalized = squashed
        words = morphology.analyze_and_disambiguate(normalized).best_analysis()
        out[text] = " | ".join(_word_tags(w) for w in words)
        if i % 500 == 0:
            print(f"{i}/{len(texts)}", flush=True)
    return out


def bank_texts() -> list[str]:
    texts = []
    for path in sorted((REPO / "data" / "textbank").rglob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                texts.append(json.loads(line)["text"])
    return list(dict.fromkeys(texts))


if __name__ == "__main__":
    known = {}
    if CACHE.exists() and "--rebuild" not in sys.argv:
        known = {json.loads(l)["text"]: json.loads(l)["morph"] for l in CACHE.read_text(encoding="utf-8").splitlines()}
    todo = [t for t in bank_texts() if t not in known]
    print(f"{len(known)} cached, {len(todo)} to analyze")
    known.update(analyze_all(todo) if todo else {})
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text("".join(json.dumps({"text": t, "morph": m}, ensure_ascii=False) + "\n"
                             for t, m in sorted(known.items())), encoding="utf-8")
    print(f"wrote {len(known)} analyses to {CACHE}")
