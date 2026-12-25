"""Pull a short answer out of a passage."""

# Question word -> spaCy entity labels that can answer it
EXPECTED = {
    "who": ("PERSON",),
    "when": ("DATE",),
    "where": ("GPE", "LOC", "FAC"),
}


class Extractor:
    def __init__(self, backend="rule"):
        self.backend = backend
        if backend == "transformer":
            from transformers import pipeline
            self.model = pipeline("question-answering",
                                  model="distilbert-base-cased-distilled-squad")
        elif backend == "rule":
            import spacy
            self.model = spacy.load("en_core_web_sm")
        else:
            raise ValueError(f"Unknown backend: {backend}")

    def extract(self, question, passage):
        """Return the answer string, or None if nothing suitable is found."""
        if self.backend == "transformer":
            return self.model(question=question, context=passage)["answer"].strip() or None
        labels = EXPECTED.get(question.lower().split()[0])
        if not labels:
            return None
        for ent in self.model(passage).ents:
            # skip entities that only repeat the question
            if ent.label_ in labels and ent.text.lower() not in question.lower():
                return ent.text
        return None


if __name__ == "__main__":
    print(Extractor().extract("Who created Python?",
                              "Python was created by Guido van Rossum."))
