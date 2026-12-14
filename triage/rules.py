"""The safety layer: red-flag phrases that raise a request to a critical cell.

Rules only ever raise. Patterns live in data/config/safety_phrases.yaml, written in normal
Turkish; see that file for the syntax.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from triage.normalize import fold

PHRASES_PATH = Path(__file__).resolve().parent.parent / "data" / "config" / "safety_phrases.yaml"
PROTOCOL_PATH = PHRASES_PATH.with_name("protocol.yaml")  # source of the `passed` fact
_GAP = r"(?:\s+\w+){0,4}"
# Rules and protocol facts skip negated matches by default; evaluate --plain-rules turns this off
# to reproduce results from before 2026-12-14.
NEGATION_AWARE = True

# Turkish negates a verb with a suffix right after the stem: bayıl-ma-dı, morar-mı-yor, ist-e-mi-yor.
# Checked on what follows the pattern in its last word. Nominal forms stay affirmative:
# "bayılma geçirdi" (had a faint), "bayılmak üzere" (about to faint), "bayılmaya başladı".
_NEG_SUFFIX = re.compile(r"[aeiu]?m(?:[ae](?:d|z|m|y(?![ae]$))|[iu]yor?)")  # "-mıyo" typed
# A word right after the phrase that says it is absent or over: "göğsümde ağrı yok", "geçti".
_NEGATORS = frozenset({"yok", "yoktu", "yokmus", "degil", "degildi", "olmadi", "olmuyor",
                       "gecti", "gecmis", "duzeldi", "kalmadi"})
_FILLERS = frozenset({"falan", "filan", "hic", "de", "da", "artik", "sey", "durumu", "durum", "gibi"})
# Patterns that are negative themselves ("nefes alamı", "uyanmı", "yaşamak istem").
_SELF_NEGATIVE = re.compile(r"(?:m[iu]|em)$")


@dataclass(frozen=True)
class Rule:
    cell: str  # e.g. "breathing/critical"
    pattern: str  # as written in the config
    regex: re.Pattern
    not_after: tuple[str, ...] = ()  # roots that must not come right before the match
    unless: tuple[str, ...] = ()  # roots that, anywhere in the text, stop the rule
    unless_in_match: tuple[str, ...] = ()  # roots that stop the rule when inside the matched words
    negation_aware: bool = True  # skip matches that are negated ("bayılmadı", "ağrı yok")
    passed: tuple[tuple[re.Pattern, bool], ...] = ()  # (pattern, self-negative): "it has passed" stops this rule


@dataclass(frozen=True)
class RuleHit:
    cell: str
    pattern: str
    matched: str  # the folded words that matched


def compile_pattern(pattern: str) -> re.Pattern:
    """Turns "göğs(üm/ü) (ağrı/sıkış) ... baş" into a regex over folded text."""
    parts = []
    for token in fold(pattern, keep="()/.").split():
        if token == "...":
            parts.append(_GAP)
            continue
        # A group that starts the word is a required choice: "(birden/aniden)", "(dudak/dil)".
        # A group after a stem lists suffix variants and is optional: "düştü(m)", "nefes(im/i)".
        token_regex = re.sub(
            r"\(([^()]*)\)",
            lambda m: ("(?:" + "|".join(re.escape(alt) for alt in m.group(1).split("/")) + ")"
                       + ("" if m.start() == 0 else "?")),
            token,
        )
        parts.append(r"\s+" + token_regex + r"\w*")
    # Each word must start at a word boundary; a word may continue past the pattern (suffixes).
    # What follows the last word's pattern is kept as "rest", for the negation check.
    if parts and parts[-1].endswith(r"\w*"):
        parts[-1] = parts[-1].removesuffix(r"\w*") + r"(?P<rest>\w*)"
    regex = "".join(parts).removeprefix(r"\s+")
    return re.compile(r"\b" + regex)


def is_self_negative(pattern: str) -> bool:
    last = re.sub(r"\([^()]*\)", "", fold(pattern, keep="()/.").split()[-1])
    return bool(_SELF_NEGATIVE.search(last))


def is_negated(folded: str, match: re.Match, self_negative: bool) -> bool:
    """True when the matched phrase is negated or said to be over."""
    rest = match.groupdict().get("rest") or ""
    if _NEG_SUFFIX.match(rest):
        return True
    if self_negative:
        return False  # "nefes alamıyorum, başka bir şey yok" stays critical
    after = folded[match.end():].split()[:3]
    if after and after[0] in _FILLERS:
        after = after[1:]
    if not after or after[0] not in _NEGATORS:
        return False
    return not (after[0] == "degil" and len(after) > 1 and after[1].startswith("mi"))  # tag question


def load_rules(path: Path = PHRASES_PATH, negation_aware: bool | None = None) -> list[Rule]:
    if negation_aware is None:
        negation_aware = NEGATION_AWARE
    with path.open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    with PROTOCOL_PATH.open(encoding="utf-8") as f:
        passed = tuple((compile_pattern(p), is_self_negative(p)) for p in yaml.safe_load(f)["facts"]["passed"])
    stop_when_passed = set(config.get("stop_when_passed", ()))
    rules = []
    for cell, entries in config["rules"].items():
        if not cell.endswith("/critical"):
            raise ValueError(f"safety rules may only target critical cells, not {cell!r}")
        for entry in entries:
            rules.append(Rule(
                cell=cell,
                pattern=entry["pattern"],
                regex=compile_pattern(entry["pattern"]),
                not_after=tuple(fold(w) for w in entry.get("not_after", ())),
                unless=tuple(fold(w) for w in entry.get("unless", ())),
                unless_in_match=tuple(fold(w) for w in entry.get("unless_in_match", ())),
                negation_aware=negation_aware,
                passed=passed if negation_aware and cell in stop_when_passed else (),
            ))
    return rules


def find_hits(text: str, rules: list[Rule]) -> list[RuleHit]:
    """Every rule that fires on the text, in config order."""
    folded = fold(text)
    words = folded.split()
    hits = []
    for rule in rules:
        if rule.unless and any(w.startswith(rule.unless) for w in words):
            continue
        if rule.passed and any(not is_negated(folded, m, neg)
                               for p, neg in rule.passed for m in p.finditer(folded)):
            continue
        for match in rule.regex.finditer(folded):
            before = folded[:match.start()].split()
            if before and rule.not_after and before[-1].startswith(rule.not_after):
                continue
            if rule.unless_in_match and any(w.startswith(rule.unless_in_match)
                                            for w in match.group(0).split()):
                continue
            if rule.negation_aware and is_negated(folded, match, is_self_negative(rule.pattern)):
                continue
            hits.append(RuleHit(rule.cell, rule.pattern, match.group(0)))
            break
    return hits
