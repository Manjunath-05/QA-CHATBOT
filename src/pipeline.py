"""Try the knowledge base first, then retrieval plus extraction."""
from extractor import Extractor
from kb_qa import KnowledgeBaseQA
from retriever import TfidfRetriever


class QAPipeline:
    def __init__(self, extractor_backend="rule"):
        self.kb = KnowledgeBaseQA()
        self.retriever = TfidfRetriever()
        self.extractor = Extractor(extractor_backend)

    def answer(self, question):
        hit = self.kb.query(question)
        if hit:
            return {**hit, "source": "knowledge_base"}
        for passage, score in self.retriever.retrieve(question):
            answer = self.extractor.extract(question, passage["text"])
            if answer:
                return {"answer": answer, "source": "retrieval",
                        "passage_id": passage["id"], "score": round(score, 3)}
        return {"answer": None, "source": "none"}


if __name__ == "__main__":
    print(QAPipeline().answer("Who created Python?"))
