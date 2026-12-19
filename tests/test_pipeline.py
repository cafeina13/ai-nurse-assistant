from triage.pipeline import Settings, Triage


class FixedModel:
    """A stand-in model that always predicts one cell with a given confidence."""

    def __init__(self, cell: str, confidence: float):
        self.name = "fixed"
        self.cell, self.confidence = cell, confidence

    def predict_proba(self, texts):
        rest = (1 - self.confidence) / 27
        return [{self.cell: self.confidence, "unclear/soon": rest} for _ in texts]


def run(text, cell="comfort_supplies/routine", confidence=0.95, **kw):
    return Triage(FixedModel(cell, confidence)).run(text, **kw)


def test_buttons_skip_the_model():
    result = run("[Su]", cell="pain/critical", channel="button")
    assert result.cell == "comfort_supplies/routine"
    assert result.confidence is None and not result.interrupt


def test_rule_wins_over_the_model():
    result = run("Nefes alamıyorum", cell="comfort_supplies/routine", confidence=0.99)
    assert result.cell == "breathing/critical"
    assert any(r.startswith("rule:") for r in result.reasons)
    # A rule hit the model disagrees with tops the queue but does not interrupt.
    assert not result.interrupt


def test_rule_and_model_agree_interrupts():
    result = run("Nefes alamıyorum", cell="breathing/critical", confidence=0.6)
    assert result.cell == "breathing/critical" and result.interrupt


def test_confident_model_alone_interrupts():
    assert run("bir şey oldu çabuk", cell="unclear/critical", confidence=0.95).interrupt
    assert not run("bir şey oldu çabuk", cell="unclear/critical", confidence=0.7).interrupt


def test_low_confidence_is_flagged_uncertain():
    assert run("hmm", cell="information/routine", confidence=0.3).uncertain
    assert not run("hmm", cell="information/routine", confidence=0.8).uncertain


def test_patient_context_raises_toilet_help():
    assisted = run("tuvalete gitmem lazım", cell="physical_help/routine", mobility="needs_assistance")
    independent = run("tuvalete gitmem lazım", cell="physical_help/routine", mobility="independent")
    assert assisted.cell == "physical_help/soon"
    assert independent.cell == "physical_help/routine"
    assert run("[Tuvalet]", channel="button", mobility="bedbound").cell == "physical_help/soon"


def test_results_carry_a_version():
    assert run("su").version.startswith("rules:")


def test_settings_change_thresholds():
    strict = Triage(FixedModel("unclear/critical", 0.8), settings=Settings(interrupt_above=0.75))
    assert strict.run("bir şey oldu").interrupt



class FixedStatus:
    name = "fixed-status"

    def __init__(self, negated: float, resolved: float = 0.0):
        self.proba = {"affirmed": 1 - negated - resolved, "negated": negated, "resolved": resolved}

    def status_proba(self, texts):
        return [self.proba for _ in texts]


def veto_run(model_cell="breathing/critical", veto_cell="breathing/routine", veto_confidence=0.97,
             status=None):
    """The main model says critical; the veto model (BERTurk in practice) says veto_cell."""
    triage = Triage(FixedModel(model_cell, 0.9), settings=Settings(veto_below=0.1),
                    veto=FixedModel(veto_cell, veto_confidence), status=status)
    return triage.run("nefesim daralmıyor")


def test_veto_lowers_a_critical_to_soon_and_flags_it():
    result = veto_run()
    assert result.cell == "breathing/soon"  # never below soon
    assert result.uncertain and not result.interrupt
    assert any(r.startswith("veto:") for r in result.reasons)


def test_veto_needs_a_confident_veto_model():
    assert veto_run(veto_cell="breathing/critical").cell == "breathing/critical"


def test_veto_with_a_status_model_needs_it_to_say_absent_or_over():
    assert veto_run(status=FixedStatus(0.9)).cell == "breathing/soon"
    assert veto_run(status=FixedStatus(0.2)).cell == "breathing/critical"


def test_veto_never_lowers_self_harm():
    assert veto_run(model_cell="emotional/critical", veto_cell="emotional/routine",
                    status=FixedStatus(0.9)).cell == "emotional/critical"


def test_veto_lowers_a_fall_or_bleeding_only_when_it_did_not_happen():
    fall = dict(model_cell="fall_injury/critical", veto_cell="fall_injury/soon")
    assert veto_run(**fall, status=FixedStatus(0.8, 0.1)).cell == "fall_injury/soon"  # "kan kusmadım"
    assert veto_run(**fall, status=FixedStatus(0.1, 0.8)).cell == "fall_injury/critical"  # "düştüm, kalktım"
    assert veto_run(**fall).cell == "fall_injury/critical"  # no status model: cannot tell them apart


def test_veto_is_off_by_default():
    triage = Triage(FixedModel("breathing/critical", 0.9), veto=FixedModel("breathing/routine", 0.97))
    assert triage.run("nefesim daralmıyor").cell == "breathing/critical"


def test_protocol_override_keeps_the_classifiers_own_answer_in_the_reason():
    from triage.protocol import PROTOCOL_ONLY_CONFIDENCE, HybridModel
    inner = FixedModel("other_symptom/soon", 0.83)
    inner.settings = {}
    result = Triage(HybridModel(inner, mode="critical"), rules=[]).run("koyu renkli kustum, kahve telvesi gibi")
    assert result.cell == "fall_injury/critical" and not result.interrupt
    assert result.confidence == PROTOCOL_ONLY_CONFIDENCE  # still below the ringing threshold
    assert result.reasons[0] == "model: other_symptom/soon (0.83)"
