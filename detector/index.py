"""Retrieval step: a searchable TF-IDF vector index over bug reports."""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

REQUIRED = ["bug_id", "title", "description"]
OPTIONAL = ["component", "severity", "status"]


def load_bugs(source) -> pd.DataFrame:
    """Load and validate a bug CSV (path or file-like object)."""
    df = pd.read_csv(source, dtype=str, keep_default_na=False)
    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing)}")
    for col in OPTIONAL:
        if col not in df.columns:
            df[col] = ""
    df["bug_id"] = df["bug_id"].str.strip()
    if df.empty:
        raise ValueError("CSV contains no bug reports")
    if (df["bug_id"] == "").any():
        raise ValueError("Every row needs a bug_id")
    if df["bug_id"].duplicated().any():
        raise ValueError("bug_id values must be unique")
    return df.reset_index(drop=True)


def _text(title, description):
    return f"{title} {title} {description}"  # title counts double


class BugIndex:
    """Cosine search blending word TF-IDF with character n-gram TF-IDF."""

    def __init__(self, bugs: pd.DataFrame, word_weight: float = 0.5):
        self.bugs = bugs.reset_index(drop=True)
        self.word_weight = word_weight
        texts = [_text(t, d) for t, d in zip(self.bugs.title, self.bugs.description)]
        self._word = TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                     sublinear_tf=True, strip_accents="unicode")
        self._char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                     sublinear_tf=True, strip_accents="unicode")
        self._word_m = self._word.fit_transform(texts)
        self._char_m = self._char.fit_transform(texts)

    def search(self, title, description="", k=3, exclude_id=None) -> list[dict]:
        """Return the k most similar bugs, each with a 0-1 `similarity`."""
        q = [_text(title, description)]
        scores = (self.word_weight * linear_kernel(self._word.transform(q), self._word_m)[0]
                  + (1 - self.word_weight) * linear_kernel(self._char.transform(q), self._char_m)[0])
        hits = []
        for i in scores.argsort(kind="stable")[::-1]:
            row = self.bugs.iloc[int(i)]
            if len(hits) == k or scores[i] <= 0:
                break
            if exclude_id and row.bug_id == exclude_id:
                continue
            hits.append({**row.to_dict(), "similarity": round(float(min(scores[i], 1)), 4)})
        return hits
