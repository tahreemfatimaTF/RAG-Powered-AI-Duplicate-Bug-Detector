"""RAG pipeline: retrieve -> augment prompt -> generate verdicts."""
import time

import pandas as pd

from .index import BugIndex
from .llm import OllamaClient


class DuplicateDetector:
    def __init__(self, bugs: pd.DataFrame, llm=None, top_k: int = 3):
        self.index = BugIndex(bugs)
        self.llm = llm or OllamaClient()
        self.top_k = top_k

    def check(self, title, description="", exclude_id=None) -> dict:
        t0 = time.perf_counter()
        hits = self.index.search(title, description, self.top_k, exclude_id)
        t1 = time.perf_counter()
        answers = {a["bug_id"]: a for a in self.llm.assess(title, description, hits)} if hits else {}
        t2 = time.perf_counter()
        matches = []
        for h in hits:
            a = answers.get(h["bug_id"])
            matches.append({
                **h,
                "verdict": "Not assessed" if a is None else
                           "Duplicate" if a["is_duplicate"] else "Not duplicate",
                "confidence": a["confidence"] if a else None,
                "reason": a["reason"] if a else "The model gave no answer for this bug.",
            })
        return {"title": title, "description": description, "matches": matches,
                "duplicates": [m["bug_id"] for m in matches if m["verdict"] == "Duplicate"],
                "retrieval_ms": round((t1 - t0) * 1000, 2),
                "llm_s": round(t2 - t1, 2), "total_s": round(t2 - t0, 2)}


def _safe(value):
    """Stop spreadsheet apps from running exported text as a formula."""
    return "'" + value if isinstance(value, str) and value[:1] in ("=", "+", "-", "@") else value


def results_to_frame(results) -> pd.DataFrame:
    """Flatten results into one export row per (new bug, candidate)."""
    rows = [{"new_bug": r.get("id", ""), "new_title": r["title"], "matched_bug_id": m["bug_id"],
             "matched_title": m["title"], "similarity": m["similarity"], "verdict": m["verdict"],
             "confidence": m["confidence"], "ai_reasoning": m["reason"], "total_s": r["total_s"]}
            for r in results for m in r["matches"]]
    cols = ["new_bug", "new_title", "matched_bug_id", "matched_title", "similarity",
            "verdict", "confidence", "ai_reasoning", "total_s"]
    return pd.DataFrame(rows, columns=cols).map(_safe)
