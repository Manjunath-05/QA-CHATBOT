"""Exact Match, token F1, retrieval hit-rate@3 and latency."""
import json
import re
import time
from collections import Counter

from pipeline import QAPipeline
from retriever import DATA


def tokens(text):
    return re.sub(r"\b(a|an|the)\b|[^\w\s]", " ", (text or "").lower()).split()


def f1(prediction, gold):
    p, g = tokens(prediction), tokens(gold)
    same = sum((Counter(p) & Counter(g)).values())
    if not same:
        return 0.0
    precision, recall = same / len(p), same / len(g)
    return 2 * precision * recall / (precision + recall)


def main():
    qa = QAPipeline()
    rows, hits = [], []
    for item in json.loads((DATA / "qa_pairs.json").read_text(encoding="utf-8")):
        question, gold = item["question"], item["answer"]
        start = time.perf_counter()
        result = qa.answer(question)
        seconds = time.perf_counter() - start
        predicted = result["answer"]
        rows.append({"question": question, "gold": gold, "predicted": predicted,
                     "em": float(tokens(predicted) == tokens(gold)),
                     "f1": f1(predicted, gold), "seconds": seconds})
        # hit-rate only counts questions that the knowledge base does not answer
        if result["source"] != "knowledge_base":
            found = qa.retriever.retrieve(question, k=3)
            hits.append(any(gold.lower() in p["text"].lower() for p, _ in found))
        print(f"EM={rows[-1]['em']:.0f} F1={rows[-1]['f1']:.2f}  {question} -> {predicted}")
    summary = {
        "questions": len(rows),
        "exact_match": sum(r["em"] for r in rows) / len(rows),
        "token_f1": sum(r["f1"] for r in rows) / len(rows),
        "retrieval_hit_rate_at_3": sum(hits) / len(hits),
        "avg_seconds": sum(r["seconds"] for r in rows) / len(rows),
    }
    print(summary)
    (DATA / "evaluation_report.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
