from pathlib import Path

from streamlit.testing.v1 import AppTest

from detector import OllamaClient

APP = str(Path(__file__).parents[1] / "app.py")


def test_dashboard_check_flow(monkeypatch):
    monkeypatch.setattr(OllamaClient, "available", lambda self: True)
    monkeypatch.setattr(OllamaClient, "assess", lambda self, t, d, c: [
        {"bug_id": x["bug_id"], "is_duplicate": x["bug_id"] == "BUG-005", "confidence": 95, "reason": "same"} for x in c])
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception
    assert any("BUG-005" in e.value for e in at.error)
    next(b for b in at.button if b.label == "Run batch").click().run()
    assert not at.exception
    assert any(m.label == "Bugs checked" and m.value == "4" for m in at.metric)


def test_dashboard_offline(monkeypatch):
    monkeypatch.setattr(OllamaClient, "available", lambda self: False)
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert at.button[0].disabled
