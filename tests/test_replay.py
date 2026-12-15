import json

import pytest

from triage.models import make_model


def test_replay_plays_back_dumped_probabilities(tmp_path):
    rows = [{"text": "nefesim daraliyor", "proba": {"breathing/critical": 0.8, "breathing/soon": 0.2}},
            {"text": "su lazim", "proba": {"comfort_supplies/routine": 1.0}}]
    (tmp_path / "dev.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    model = make_model(f"replay:{tmp_path}").fit([], [])
    assert model.predict_proba(["su lazim", "nefesim daraliyor"]) == [rows[1]["proba"], rows[0]["proba"]]


def test_replay_refuses_texts_it_never_saw(tmp_path):
    (tmp_path / "dev.jsonl").write_text(json.dumps({"text": "a", "proba": {"x/routine": 1.0}}) + "\n",
                                        encoding="utf-8")
    with pytest.raises(KeyError):
        make_model(f"replay:{tmp_path}").predict_proba(["b"])
