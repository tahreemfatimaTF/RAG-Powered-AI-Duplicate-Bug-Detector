"""Score the detector on labeled scenarios and write results/."""
import argparse
import json
import platform
from datetime import datetime
from pathlib import Path

import pandas as pd

from detector import DuplicateDetector, load_bugs, results_to_frame

ROOT = Path(__file__).parent
BASELINE_THRESHOLD = 0.30  # similarity-only comparison, fixed before the first run


def is_correct(expected: str, predicted: list) -> bool:
    """Positive: exactly the labeled bug is flagged. Negative: nothing is."""
    return set(predicted) == ({expected} if expected else set())


def metrics(rows, key="predicted") -> dict:
    """Case-level scores. A positive flagged with only wrong IDs is a miss."""
    tp = sum(bool(r["expected"]) and r["expected"] in r[key] for r in rows)
    fn = sum(bool(r["expected"]) and r["expected"] not in r[key] for r in rows)
    # Every wrongly flagged ID counts as a false positive.
    fp = sum(len(set(r[key]) - {r["expected"]}) for r in rows)
    tn = sum(not r["expected"] and not r[key] for r in rows)
    p = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"cases": len(rows), "exact_accuracy": round(sum(is_correct(r["expected"], r[key]) for r in rows) / len(rows), 4),
            "precision": round(p, 4), "recall": round(rec, 4),
            "f1": round(2 * p * rec / (p + rec), 4) if p + rec else 0.0,
            "tp": tp, "fp_ids": fp, "fn": fn, "tn": tn}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bugs", default=ROOT / "data/existing_bugs.csv")
    ap.add_argument("--cases", default=ROOT / "data/test_scenarios.csv")
    ap.add_argument("--out", default=ROOT / "results")
    ap.add_argument("--top-k", type=int, default=3)
    args = ap.parse_args()

    det = DuplicateDetector(load_bugs(args.bugs), top_k=args.top_k)
    if not det.llm.available():
        raise SystemExit(f"Ollama model {det.llm.model} is not reachable at {det.llm.host}")
    det.check("warm up", "login page error")  # load the model before timing

    cases = pd.read_csv(args.cases, dtype=str, keep_default_na=False)
    rows, results = [], []
    for c in cases.itertuples():
        r = {"id": c.case_id, **det.check(c.title, c.description)}
        results.append(r)
        exp = c.expected_duplicate_of
        rows.append({"case_id": c.case_id, "scenario": c.scenario, "expected": exp,
                     "retrieved": [m["bug_id"] for m in r["matches"]], "predicted": r["duplicates"],
                     "baseline": [m["bug_id"] for m in r["matches"][:1] if m["similarity"] >= BASELINE_THRESHOLD],
                     "passed": is_correct(exp, r["duplicates"]),
                     "retrieval_ms": r["retrieval_ms"], "total_s": r["total_s"]})
        print(f"{'PASS' if rows[-1]['passed'] else 'FAIL'} {c.case_id} expected={exp or 'none'} "
              f"got={r['duplicates'] or 'none'} {r['total_s']}s", flush=True)

    pos = [r for r in rows if r["expected"]]
    times = pd.Series([r["total_s"] for r in rows])
    summary = {
        "run_at": datetime.now().isoformat(timespec="seconds"), "model": det.llm.model,
        "machine": f"{platform.system()} {platform.machine()}", "top_k": args.top_k,
        "rag": metrics(rows), "similarity_only_baseline": metrics(rows, "baseline"),
        "retrieval_recall_at_k": round(sum(r["expected"] in r["retrieved"] for r in pos) / len(pos), 4) if pos else None,
        "timing": {"mean_s": round(times.mean(), 2), "median_s": round(times.median(), 2),
                   "max_s": round(times.max(), 2), "total_s": round(times.sum(), 2),
                   "mean_retrieval_ms": round(sum(r["retrieval_ms"] for r in rows) / len(rows), 2)},
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    flat = pd.DataFrame(rows)
    for col in ("retrieved", "predicted", "baseline"):
        flat[col] = flat[col].map("; ".join)
    flat.to_csv(out / "case_results.csv", index=False)
    results_to_frame(results).to_csv(out / "ai_reasoning.csv", index=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
