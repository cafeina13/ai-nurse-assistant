"""The triage pipeline: one request in, one grid cell out, with reasons.

    button? -> fixed cell
    else    -> model predicts a cell -> safety rules may raise to a critical cell
    then    -> patient context (rule 6) -> uncertainty and interrupt flags

The system orders and flags; it never decides care (core principle). Every result carries
the reasons a nurse sees and the version that produced it.
"""

from dataclasses import dataclass, field
from typing import Protocol

from triage.rules import Rule, RuleHit, find_hits, load_rules

URGENCY_RANK = {"routine": 0, "soon": 1, "critical": 2}

# Quick buttons skip the AI. "Tuvalet" can still become soon through patient context.
BUTTON_CELLS = {
    "[Su]": "comfort_supplies/routine",
    "[Tuvalet]": "physical_help/routine",
    "[Ağrı]": "pain/soon",
}
# Topics whose routine wording becomes soon for a patient who cannot walk alone (rule 6).
# The pipeline sees no topic, so it applies the rule to the whole Physical help/Routine cell.
CONTEXT_CELL = "physical_help/routine"
# Criticals the negation veto never lowers: any talk of self-harm stays critical.
VETO_EXEMPT = frozenset({"emotional/critical"})
# A fall or bleeding that is over still needs a nurse to look (labeling guide), so these are
# lowered only when the status model reads the problem as not having happened at all
# ("kan kusmadım"), not as over ("düşmüştüm ama kalktım").
VETO_IF_NEGATED_ONLY = frozenset({"fall_injury/critical"})


class CellModel(Protocol):
    name: str

    def predict_proba(self, texts: list[str]) -> list[dict[str, float]]:
        """For each text, a probability per cell label ("category/urgency")."""


@dataclass(frozen=True)
class Settings:
    uncertain_below: float = 0.5  # model confidence under this flags the card for the nurse
    interrupt_above: float = 0.9  # model confidence for a critical to interrupt on its own
    # Negation veto (off when None): a critical from any layer drops to soon when the veto model
    # puts all critical cells together below veto_below and, if a status model is given, that
    # model says the problem is absent or over with at least status_above.
    veto_below: float | None = None
    status_above: float = 0.5


@dataclass
class TriageResult:
    cell: str
    # The model's probability for its cell (a fixed value when the protocol overrode the
    # classifier); None for buttons.
    confidence: float | None
    reasons: list[str] = field(default_factory=list)
    uncertain: bool = False
    interrupt: bool = False
    version: str = ""

    @property
    def urgency(self) -> str:
        return self.cell.split("/")[1]


class Triage:
    def __init__(self, model: CellModel, rules: list[Rule] | None = None,
                 settings: Settings = Settings(), veto: CellModel | None = None, status=None):
        self.model = model
        self.rules = load_rules() if rules is None else rules
        self.settings = settings
        # The veto model reads negation well but misses criticals alone (fine-tuned BERTurk);
        # in a hybrid it is the classifier inside, so it may overrule the protocol and the rules.
        self.veto = veto if settings.veto_below is not None else None
        self.status = status if self.veto else None
        self.version = f"rules:{len(self.rules)}+model:{model.name}" + (
            f"+veto:{self.veto.name}<{settings.veto_below}" if self.veto else "") + (
            f"+status:{status.name}>={settings.status_above}" if self.status else "")

    def run(self, text: str, channel: str = "text", mobility: str | None = None) -> TriageResult:
        return self.run_many([text], [channel], [mobility])[0]

    def run_many(self, texts: list[str], channels: list[str] | None = None,
                 mobilities: list[str | None] | None = None) -> list[TriageResult]:
        channels = channels or ["text"] * len(texts)
        mobilities = mobilities or [None] * len(texts)
        free_text = [i for i, ch in enumerate(channels) if ch != "button"]
        probas = (dict(zip(free_text, self.model.predict_proba([texts[i] for i in free_text])))
                  if free_text else {})  # only buttons: nothing for the model to read
        vetoes = (dict(zip(free_text, self.veto.predict_proba([texts[i] for i in free_text])))
                  if free_text and self.veto else {})
        absent = (dict(zip(free_text, self.status.status_proba([texts[i] for i in free_text])))
                  if free_text and self.status else {})

        results = []
        for i, text in enumerate(texts):
            if channels[i] == "button":
                result = TriageResult(BUTTON_CELLS[text], None, [f"button: {text}"])
            else:
                result = self._from_text(text, probas[i], vetoes.get(i), absent.get(i))
            self._apply_context(result, mobilities[i])
            result.version = self.version
            results.append(result)
        return results

    def _from_text(self, text: str, proba: dict[str, float],
                   veto_proba: dict[str, float] | None = None,
                   status: dict[str, float] | None = None) -> TriageResult:
        model_cell, confidence = max(proba.items(), key=lambda kv: kv[1])
        model_critical = model_cell.endswith("/critical")
        # The reason names the classifier's own answer, also when the protocol overrode it.
        own_cell, own_confidence = getattr(proba, "classifier", (model_cell, confidence))
        result = TriageResult(model_cell, confidence, [f"model: {own_cell} ({own_confidence:.2f})"])
        if hasattr(self.model, "explain"):  # the protocol can say which line and facts decided
            result.reasons.append(f"protocol: {self.model.explain(text)}")
        hits = find_hits(text, self.rules)
        if hits:
            # The rule wins outright: its critical cell replaces the model's (hard rule 2).
            hit = _best_hit(hits, model_cell)
            result.cell = hit.cell
            result.reasons.append(f"rule: {hit.pattern}")
        result.uncertain = confidence < self.settings.uncertain_below and not hits
        # Alarm principle: every critical tops the queue, but only a confident one interrupts:
        # the rule and the model agree, or the model alone is very sure.
        result.interrupt = model_critical and (
            bool(hits) or confidence >= self.settings.interrupt_above)
        if veto_proba is not None:
            self._apply_veto(result, veto_proba, status)
        return result

    def _apply_veto(self, result: TriageResult, veto_proba: dict[str, float],
                    status_proba: dict[str, float] | None) -> None:
        if result.urgency != "critical" or result.cell in VETO_EXEMPT:
            return
        p_critical = sum(p for cell, p in veto_proba.items() if cell.endswith("/critical"))
        if p_critical >= self.settings.veto_below:
            return
        status = ""
        if status_proba is not None:
            negated, resolved = status_proba.get("negated", 0.0), status_proba.get("resolved", 0.0)
            if negated + resolved < self.settings.status_above:
                return
            if result.cell in VETO_IF_NEGATED_ONLY and resolved >= negated:
                return
            status = f", negated {negated:.2f} resolved {resolved:.2f}"
        elif result.cell in VETO_IF_NEGATED_ONLY:
            return  # without a status model, "it did not happen" and "it is over" look alike
        veto_cell = max(veto_proba, key=veto_proba.get)
        # Never below soon: the text named a red flag, so a nurse still looks within minutes.
        cell = veto_cell if veto_cell.endswith("/soon") else result.cell.replace("/critical", "/soon")
        result.reasons.append(f"veto: {self.veto.name} P(critical) {p_critical:.2f}{status}: "
                              f"{result.cell} -> {cell}")
        result.cell, result.interrupt, result.uncertain = cell, False, True

    @staticmethod
    def _apply_context(result: TriageResult, mobility: str | None) -> None:
        if result.cell == CONTEXT_CELL and mobility not in (None, "independent"):
            result.cell = "physical_help/soon"
            result.reasons.append("context: cannot walk alone")


def _best_hit(hits: list[RuleHit], model_cell: str) -> RuleHit:
    """Prefer the rule whose cell the model also chose, else the first in config order."""
    return next((h for h in hits if h.cell == model_cell), hits[0])
