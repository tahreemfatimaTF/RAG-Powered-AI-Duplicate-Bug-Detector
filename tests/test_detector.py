"""Fast offline tests. The live model is scored by evaluate.py."""
import io
import json
from pathlib import Path

import pandas as pd
import pytest

from detector import BugIndex, DuplicateDetector, OllamaClient, OllamaError, load_bugs, results_to_frame
from detector import llm as llm_module
from evaluate import is_correct, metrics

DATA = Path(__file__).parents[1] / "data"


@pytest.fixture(scope="module")
def bugs():
    return load_bugs(DATA / "existing_bugs.csv")


class FakeLLM:
    def __init__(self, dup=None):
        self.dup, self.seen = dup, None

    def assess(self, title, description, candidates):
        self.seen = [c["bug_id"] for c in candidates]
        return [{"bug_id": b, "is_duplicate": b == self.dup, "confidence": 90, "reason": "r"} for b in self.seen]


def test_labels_refer_to_real_bugs(bugs):
    cases = pd.read_csv(DATA / "test_scenarios.csv", keep_default_na=False)
    assert set(cases.expected_duplicate_of) - {""} <= set(bugs.bug_id)
    assert (cases.expected_duplicate_of == "").sum() == 8 and len(cases) == 16


@pytest.mark.parametrize("csv,msg", [
    ("bug_id,title\n1,a\n", "description"),
    ("bug_id,title,description\n", "no bug"),
    ("bug_id,title,description\n1,a,b\n1,c,d\n", "unique"),
    ("bug_id,title,description\n,a,b\n", "bug_id"),
])
def test_bad_csv_rejected(csv, msg):
    with pytest.raises(ValueError, match=msg):
        load_bugs(io.StringIO(csv))


def test_identical_text_ranks_first(bugs):
    b = bugs.iloc[4]
    hits = BugIndex(bugs).search(b.title, b.description)
    assert hits[0]["bug_id"] == b.bug_id and hits[0]["similarity"] > 0.99
    assert len(hits) == 3
    assert [h["similarity"] for h in hits] == sorted((h["similarity"] for h in hits), reverse=True)


def test_exclude_self(bugs):
    b = bugs.iloc[0]
    assert b.bug_id not in [h["bug_id"] for h in BugIndex(bugs).search(b.title, b.description, exclude_id=b.bug_id)]


def test_pipeline_sends_only_retrieved_bugs_to_llm(bugs):
    fake = FakeLLM("BUG-005")
    r = DuplicateDetector(bugs, fake).check("Card charged twice", "two payment transactions")
    assert fake.seen == [m["bug_id"] for m in r["matches"]] and len(fake.seen) == 3
    assert r["duplicates"] == ["BUG-005"]


def test_no_retrieval_hit_skips_llm(bugs):
    fake = FakeLLM()
    r = DuplicateDetector(bugs, fake).check("zzzz", "")
    assert r["matches"] == [] and fake.seen is None


def _reply(monkeypatch, content):
    class R:
        def raise_for_status(self): pass
        def json(self): return {"message": {"content": content}}
    monkeypatch.setattr(llm_module.requests, "post", lambda *a, **k: R())


CAND = [{"bug_id": "BUG-1", "title": "t", "description": "d"}]


def test_invented_ids_dropped_and_confidence_clamped(monkeypatch):
    _reply(monkeypatch, json.dumps({"assessments": [
        {"bug_id": "BUG-999", "is_duplicate": True, "confidence": 99, "reason": "x"},
        {"bug_id": "BUG-1", "is_duplicate": True, "confidence": 400, "reason": "y"}]}))
    out = OllamaClient().assess("t", "d", CAND)
    assert [a["bug_id"] for a in out] == ["BUG-1"] and out[0]["confidence"] == 100


@pytest.mark.parametrize("content", ["not json", "{}", "[]"])
def test_bad_model_output_raises(monkeypatch, content):
    _reply(monkeypatch, content)
    with pytest.raises(OllamaError):
        OllamaClient().assess("t", "d", CAND)


def test_ollama_offline_reports_error():
    c = OllamaClient(host="http://127.0.0.1:9", timeout=2)
    assert not c.available()
    with pytest.raises(OllamaError):
        c.assess("t", "d", CAND)


def test_export_neutralises_formulas(bugs):
    r = DuplicateDetector(bugs, FakeLLM()).check("=cmd login", "password")
    assert results_to_frame([r]).new_title.iloc[0].startswith("'=")


def test_metrics_math():
    rows = [{"expected": "A", "predicted": ["A"]}, {"expected": "B", "predicted": ["C"]},
            {"expected": "", "predicted": []}, {"expected": "", "predicted": ["D"]}]
    m = metrics(rows)
    assert (m["tp"], m["fn"], m["fp_ids"], m["tn"]) == (1, 1, 2, 1)
    assert m["exact_accuracy"] == 0.5 and m["recall"] == 0.5 and m["precision"] == 0.3333
    assert not is_correct("A", ["A", "B"])
