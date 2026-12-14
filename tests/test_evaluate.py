from triage.evaluate import Example, evaluate_negation
from triage.pipeline import Triage


class LookupModel:
    """Predicts a fixed cell per text."""

    name = "lookup"

    def __init__(self, cells: dict[str, str]):
        self.cells = cells

    def predict_proba(self, texts):
        return [{self.cells[t]: 0.9, "unclear/soon": 0.1} for t in texts]


def ex(text, cell, group, variant):
    return Example(text=text, cell=cell, slot=(*cell.split("/"), "t", "patient"), group=group, variant=variant)


def test_negation_counts_inversions_and_false_criticals():
    examples = [
        ex("a1", "breathing/soon", "g1", "affirmed"),
        ex("n1", "breathing/routine", "g1", "negated"),   # predicted critical: inverted
        ex("r1", "breathing/routine", "g1", "resolved"),
        ex("a2", "pain/critical", "g2", "affirmed"),
        ex("n2", "pain/routine", "g2", "negated"),        # predicted critical: false, not inverted
        ex("r2", "pain/routine", "g2", "resolved"),
    ]
    model = LookupModel({"a1": "breathing/soon", "n1": "breathing/critical", "r1": "breathing/routine",
                         "a2": "pain/critical", "n2": "pain/critical", "r2": "pain/routine"})
    reports = evaluate_negation(Triage(model, rules=[]), examples)
    assert reports["affirmed"]["critical_recall"]["combined"] == 1.0
    assert reports["negated"]["false_critical_rate"] == 1.0
    assert reports["negated"]["inversion_rate"] == 0.5
    assert [i["group"] for i in reports["negated"]["inversions"]] == ["g1"]
    assert reports["resolved"]["false_critical_rate"] == 0.0
    assert reports["resolved"]["inversion_rate"] == 0.0
