import json
from pathlib import Path

import pandas as pd
import streamlit as st

from detector import DuplicateDetector, OllamaClient, OllamaError, load_bugs, results_to_frame

ROOT = Path(__file__).parent
st.set_page_config(page_title="AI Duplicate Bug Detector", page_icon="🐞", layout="wide")


@st.cache_resource(show_spinner="Building search index...", max_entries=5)
def get_detector(csv_text: str | None):
    import io
    source = io.StringIO(csv_text) if csv_text else ROOT / "data/existing_bugs.csv"
    return DuplicateDetector(load_bugs(source))


def read_upload(file):
    return file.getvalue().decode("utf-8-sig")


def show_matches(result):
    dups = result["duplicates"]
    if dups:
        st.error(f"Potential duplicate of {', '.join(dups)}")
    else:
        st.success("No duplicate found among the retrieved bugs")
    a, b, c = st.columns(3)
    a.metric("Bugs retrieved", len(result["matches"]))
    b.metric("Retrieval time", f"{result['retrieval_ms']:.1f} ms")
    c.metric("Total time", f"{result['total_s']:.1f} s")
    for m in result["matches"]:
        with st.container(border=True):
            left, right = st.columns([3, 1])
            left.markdown("**" + m["bug_id"] + "** · " + m["verdict"])
            left.text(m["title"])
            left.caption("AI reasoning")
            left.text(m["reason"])
            right.metric("Similarity", f"{m['similarity']:.0%}")
            if m["confidence"] is not None:
                right.caption(f"AI confidence: {m['confidence']}%")


def downloads(results, key):
    frame = results_to_frame(results)
    a, b = st.columns(2)
    a.download_button("Download CSV", frame.to_csv(index=False).encode("utf-8-sig"),
                      "duplicate_report.csv", "text/csv", key=f"{key}_csv", width="stretch")
    b.download_button("Download JSON", json.dumps(results, indent=2),
                      "duplicate_report.json", "application/json", key=f"{key}_json", width="stretch")


st.title("AI Duplicate Bug Detector")
st.caption("Retrieves similar bugs from your database, then a local LLM decides which are duplicates.")

with st.sidebar:
    st.header("Bug database")
    upload = st.file_uploader("Existing bugs (CSV)", type="csv",
                              help="Required columns: bug_id, title, description")
    st.caption("Using your upload" if upload else "Using the synthetic sample data")
    top_k = st.slider("Bugs to retrieve", 1, 5, 3)
    llm = OllamaClient()
    online = llm.available()
    (st.success if online else st.error)(f"{llm.model}: {'ready' if online else 'not reachable'}")

try:
    detector = get_detector(read_upload(upload) if upload else None)
except (ValueError, UnicodeDecodeError) as e:
    st.error(f"Could not load the bug CSV: {e}")
    st.stop()
detector.top_k = top_k
bugs = detector.index.bugs

one, batch, quality, database = st.tabs(["Check a bug", "Batch check", "Quality results", "Bug database"])

with one:
    with st.form("single"):
        title = st.text_input("Title", "Customer billed two times")
        desc = st.text_area("Description", "Clicking the pay button quickly twice makes two charges for one order.")
        go = st.form_submit_button("Find duplicates", type="primary", disabled=not online)
    if go:
        st.session_state.pop("single_result", None)
        if not title.strip():
            st.warning("Enter a title first.")
        else:
            try:
                with st.spinner("Retrieving and comparing..."):
                    st.session_state.single_result = detector.check(title, desc)
            except OllamaError as e:
                st.error(str(e))
    if "single_result" in st.session_state:
        show_matches(st.session_state.single_result)
        downloads([st.session_state.single_result], "single")

with batch:
    st.write("Upload new bugs with bug_id, title and description, or use the sample scenarios.")
    new_file = st.file_uploader("New bugs (CSV)", type="csv", key="new")
    try:
        if new_file:
            new = load_bugs(new_file)
        else:
            new = pd.read_csv(ROOT / "data/test_scenarios.csv", keep_default_na=False).rename(columns={"case_id": "bug_id"})
    except (ValueError, UnicodeDecodeError) as e:
        st.error(f"Could not load the new bugs: {e}")
        new = None
    if new is not None:
        limit = st.number_input("Number of bugs to check", 1, len(new), min(4, len(new)))
        if st.button("Run batch", type="primary", disabled=not online):
            done, failed, bar = [], [], st.progress(0.0)
            for n, row in enumerate(new.head(int(limit)).itertuples(), 1):
                bar.progress((n - 1) / limit, f"Checking {row.bug_id} ({n} of {limit})")
                try:
                    done.append({"id": row.bug_id, **detector.check(row.title, row.description, row.bug_id)})
                except OllamaError as e:
                    failed.append(f"{row.bug_id}: {e}")
            bar.empty()
            st.session_state.batch_result, st.session_state.batch_failed = done, failed
    for msg in st.session_state.get("batch_failed", []):
        st.error(msg)
    if st.session_state.get("batch_result"):
        res = st.session_state.batch_result
        a, b, c = st.columns(3)
        a.metric("Bugs checked", len(res))
        b.metric("With duplicates", sum(bool(r["duplicates"]) for r in res))
        c.metric("Average time", f"{sum(r['total_s'] for r in res) / len(res):.1f} s")
        st.dataframe(results_to_frame(res), hide_index=True, width="stretch")
        downloads(res, "batch")

with quality:
    path = ROOT / "results/metrics.json"
    if not path.exists():
        st.info("No results yet. Run: python evaluate.py")
    else:
        m = json.loads(path.read_text(encoding="utf-8"))
        st.caption(f"Measured {m['run_at']} with {m['model']} on {m['rag']['cases']} synthetic labeled cases")
        cols = st.columns(5)
        for col, (label, val) in zip(cols, [
            ("Accuracy", f"{m['rag']['exact_accuracy']:.0%}"), ("Precision", f"{m['rag']['precision']:.0%}"),
            ("Recall", f"{m['rag']['recall']:.0%}"), ("Retrieval recall", f"{m['retrieval_recall_at_k']:.0%}"),
            ("Average time", f"{m['timing']['mean_s']:.1f} s")]):
            col.metric(label, val)
        st.dataframe(pd.read_csv(ROOT / "results/case_results.csv", keep_default_na=False),
                     hide_index=True, width="stretch")

with database:
    st.metric("Indexed bugs", len(bugs))
    st.dataframe(bugs, hide_index=True, width="stretch")
