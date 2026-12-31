# RAG-Powered AI Duplicate Bug Detector

[![Tests](https://github.com/tahreemfatimaTF/RAG-Powered-AI-Duplicate-Bug-Detector/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/tahreemfatimaTF/RAG-Powered-AI-Duplicate-Bug-Detector/actions/workflows/tests.yml)

Finds bug reports that describe a problem you already have on file. It searches
your existing bugs, passes the closest ones to a local LLM, and shows which are
duplicates and why. Everything runs on your machine with no paid APIs.

## How it works

1. **Retrieve:** a TF-IDF index (words plus character fragments) finds the 3 most similar existing bugs.
2. **Augment:** only those bugs are added to the prompt, next to the new report.
3. **Generate:** `gemma3:4b` gives a verdict, confidence and reason for each one. Answers are limited to the retrieved bug IDs.

The similarity score comes from the search index. The verdict and confidence come
from the LLM, and the confidence is the model's own estimate, not a probability.

## Setup

Needs Python 3.11+ and [Ollama](https://ollama.com).

```
ollama pull gemma3:4b
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```
python -m streamlit run app.py --server.address localhost  # dashboard at http://localhost:8501
python -m pytest      # offline tests, no Ollama needed
python evaluate.py    # scores the live model, rewrites results/
```

`--server.address localhost` keeps the dashboard reachable only from your own computer.

GitHub Actions runs the offline tests on every push and pull request. The live AI
evaluation needs Ollama, so it is run by hand with `evaluate.py`.

## Use your own bugs

Upload a CSV with `bug_id`, `title` and `description`. The columns `component`,
`severity` and `status` are optional. For use in a script:

```python
from detector import DuplicateDetector, load_bugs

detector = DuplicateDetector(load_bugs("my_bugs.csv"))
result = detector.check("Customer billed twice", "Two charges for one order")
print(result["duplicates"], result["total_s"])
```

Set `OLLAMA_MODEL` or `OLLAMA_URL` to use a different model or server.
To score it on your own labels: `python evaluate.py --bugs bugs.csv --cases cases.csv --out my_results`
(copy the columns of `data/test_scenarios.csv`).

## Measured results

One run on 2026-12-31 with `gemma3:4b` on a CPU-only Windows PC, 16 synthetic labeled cases
(8 duplicates, 8 non-duplicates), after one warm-up call:

| | RAG (search + LLM) | Search score alone (threshold 0.30) |
|---|---|---|
| Correct cases | 16 of 16 | 12 of 16 |
| Precision | 100% | 70% |
| Recall | 100% | 87.5% |

- The labeled bug was among the 3 retrieved in all 8 duplicate cases.
- **Time per bug:** mean 26.75 s, median 25.6 s, max 35.35 s. Retrieval takes about 6 ms; the rest is the LLM.
- **Offline tests:** 18 passed (16 detector, 2 dashboard).
- The verdicts were right, but the AI's wording was sometimes loose. In POS-08 it calls a session timeout an "account lockout".

Raw output is in `results/`: `metrics.json`, `case_results.csv`, `ai_reasoning.csv`,
`evaluation_log.txt` and the two `unit_tests_*.txt` files.

## Features

- Checks one bug or a whole CSV, with CSV and JSON reports.
- Records retrieval and total time for every check.
- Measures accuracy, precision and recall against labeled duplicates and non-duplicates.
- Reusable `detector` package that works with any bug CSV.

## Limitations

- Search compares wording, not meaning. A duplicate that shares almost no words with the original can be missed.
- The test data is small and synthetic, so the scores don't predict accuracy on real bugs.
- Treat verdicts as suggestions and have a person confirm before closing a bug.

## Files

- `app.py`: dashboard
- `detector/`: index, LLM client and pipeline
- `evaluate.py`: labeled evaluation
- `data/`: 24 synthetic bugs and 16 labeled scenarios
- `tests/`: offline tests
- `results/`: recorded output from actual runs
- `DEMO.md`: demo script
