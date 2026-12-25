"""Passage retrieval using TF-IDF (default) or BM25."""
import json
from pathlib import Path

from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA = Path(__file__).resolve().parent.parent / "data"


def load_passages():
    return json.loads((DATA / "passages.json").read_text(encoding="utf-8"))


class TfidfRetriever:
    def __init__(self, passages=None):
        self.passages = passages or load_passages()
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform(p["text"] for p in self.passages)

    def retrieve(self, query, k=3):
        """Return up to k (passage, score) pairs with a score above zero."""
        scores = cosine_similarity(self.vectorizer.transform([query]), self.matrix)[0]
        ranked = sorted(zip(self.passages, scores), key=lambda x: -x[1])[:k]
        return [(p, float(s)) for p, s in ranked if s > 0]


class BM25Retriever:
    def __init__(self, passages=None):
        self.passages = passages or load_passages()
        self.index = BM25Okapi([p["text"].lower().split() for p in self.passages])

    def retrieve(self, query, k=3):
        scores = self.index.get_scores(query.lower().rstrip("?").split())
        ranked = sorted(zip(self.passages, scores), key=lambda x: -x[1])[:k]
        return [(p, float(s)) for p, s in ranked if s > 0]


if __name__ == "__main__":
    for passage, score in TfidfRetriever().retrieve("Who created Python?"):
        print(f"{score:.3f}  {passage['text']}")
