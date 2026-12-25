"""Answer questions from the structured knowledge base."""
import json
import re
from pathlib import Path

KB_PATH = Path(__file__).resolve().parent.parent / "data" / "kb.json"


class KnowledgeBaseQA:
    def __init__(self, path=KB_PATH):
        self.kb = json.loads(Path(path).read_text(encoding="utf-8"))

    def query(self, question):
        """Match an entity and one of its attributes named in the question."""
        words = set(re.findall(r"[a-z]+", question.lower()))
        for entity, facts in self.kb.items():
            if entity not in words:
                continue
            for attribute, value in facts.items():
                if attribute in words:
                    return {"answer": value, "entity": entity, "attribute": attribute}
        return None


if __name__ == "__main__":
    print(KnowledgeBaseQA().query("What is the capital of Japan?"))
