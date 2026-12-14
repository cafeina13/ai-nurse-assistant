import pytest

from triage.normalize import fold
from triage.rules import compile_pattern, find_hits, load_rules

RULES = load_rules()


def cells(text):
    return [h.cell for h in find_hits(text, RULES)]


def test_fold():
    assert fold("Göğsüm SIKIŞIYOR!!") == "gogsum sikisiyor"
    assert fold("İlacımı") == "ilacimi"
    assert fold("gelinnn çabuuuk") == "gelin cabuk"


def test_pattern_syntax():
    # A leading group is a required choice; a group after a stem is an optional suffix.
    assert compile_pattern("(birden/aniden) baş").search("aniden basim")
    assert not compile_pattern("(birden/aniden) baş").search("basim")
    assert compile_pattern("düştü(m)").search("dustu")
    # "..." allows up to four words in between.
    assert compile_pattern("göğs ... ağrı").search("gogsume bi agri saplandi")
    assert not compile_pattern("göğs ... ağrı").search("gogsum bir iki uc dort bes agri")


@pytest.mark.parametrize("text, cell", [
    ("Nefes alamıyorum", "breathing/critical"),
    ("nefes alamiyom", "breathing/critical"),
    ("BABAM BOĞULUYOR", "breathing/critical"),
    ("göğsüme bi ağrı saplandı", "pain/critical"),
    ("Annem uyanmıyor", "neuro/critical"),
    ("yüzü kaydı, konuşamıyor", "neuro/critical"),
    ("Babam düştü", "fall_injury/critical"),
    ("Babam düştü, ateşi de var", "fall_injury/critical"),
    ("yatak kan içinde kaldı", "fall_injury/critical"),
    ("dudaklarım şişti", "medication/critical"),
    ("ölmek istiyorum", "emotional/critical"),
    ("yaşamak istemiyorum", "emotional/critical"),
])
def test_red_flags_fire(text, cell):
    assert cell in cells(text)


@pytest.mark.parametrize("text", [
    "Su alabilir miyim",
    "Ateşim düştü",  # good news, not a fall
    "Annemin ateşi düştü, rahatladı",  # found in the live demo replay
    "Babamın tansiyonu düştü",
    "maskem düştü",  # an object, not a person
    "kan sonuçlarım sisteme düştü mü",
    "Oksijen maskesi yüzümden kaydı",  # the mask slid, not the face
    "bilinci yerinde, uyuyor",
])
def test_known_traps_do_not_fire(text):
    assert cells(text) == []


def test_rules_only_target_critical_cells():
    assert all(rule.cell.endswith("/critical") for rule in RULES)


@pytest.mark.parametrize("text", [
    "Babam bayılmadı, sadece başı döndü",  # negative suffix
    "dudakları morarmıyor",
    "göğsümde ağrı yok",  # a negating word right after the phrase
    "göğsümde ağrı falan yok",
    "kan kusmadı",
    "nefesim kesilmedi",
    "ölmek istemiyorum",
    "göğüs ağrısı geçti",
])
def test_negated_red_flags_do_not_fire(text):
    assert cells(text) == []


@pytest.mark.parametrize("text, cell", [
    ("nefes alamıyorum, başka bir şey yok", "breathing/critical"),  # the phrase is negative itself
    ("babam bayıldı, ateşi yok", "neuro/critical"),  # "yok" belongs to the fever
    ("annem bayılmak üzere", "neuro/critical"),  # nominal forms are not negation
    ("bayılma geçirdi", "neuro/critical"),
    ("göğsüm ağrıyor değil mi", "pain/critical"),  # a tag question, not negation
    ("uyanmıyor", "neuro/critical"),
])
def test_affirmed_red_flags_still_fire(text, cell):
    assert cell in cells(text)


def test_negation_check_can_be_turned_off():
    plain = load_rules(negation_aware=False)
    assert [h.cell for h in find_hits("Babam bayılmadı", plain)] == ["neuro/critical"]


@pytest.mark.parametrize("text", [
    "bayılma durumu yok",  # a filler noun before "yok"
    "nefesim tıkanmıyo",  # typed "-mıyo"
    "Boğulur gibi oldum ama şimdi geçti",  # breathing, pain and neuro stop when passed
    "babamın göğsü ağrıyo demiştim ama geçti şimdi iyi",
])
def test_negated_or_passed_do_not_fire(text):
    assert cells(text) == []


@pytest.mark.parametrize("text, cell", [
    ("Yataktan düşmüştüm ama şimdi geçti", "fall_injury/critical"),  # a fall stays critical
    ("kan kustum ama şimdi geçti", "fall_injury/critical"),
    ("nefes alamıyorum, hiç geçmedi", "breathing/critical"),  # "geçmedi" is not "geçti"
])
def test_passed_does_not_stop_falls_bleeding_or_unpassed(text, cell):
    assert cell in cells(text)
