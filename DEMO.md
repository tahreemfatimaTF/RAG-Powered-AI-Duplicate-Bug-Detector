# Demo script (about 3 minutes)

Before you start: run `python -m streamlit run app.py --server.address localhost` and check one bug, so the model is already loaded.

1. **Problem (20 s).** "Testers log the same bug in different words, and someone has to compare them by hand."
2. **Database (20 s).** Open *Bug database*. "These 24 synthetic bugs are indexed. You can upload your own CSV."
3. **Duplicate (50 s).** In *Check a bug*, submit the prefilled "Customer billed two times". Point out the retrieved IDs, similarity scores, AI reasoning and time. The labeled original is BUG-005.
4. **Not a duplicate (40 s).** Enter "Map does not load on store locator" / "The store locator page shows a grey box where the map should be." The database has no matching bug.
5. **Batch (20 s).** Open *Batch check*, run 2 bugs, then download the CSV.
6. **Results (30 s).** Open *Quality results*. Show the measured scores, including any failed cases.

Close: "Search finds the candidates, the local model explains the decision, and a person confirms it."
