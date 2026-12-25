"""Rule-based intent detection with one turn of context."""
import re

INTENTS = {
    "greet": r"^(hi|hello|hey)\b",
    "thanks": r"\b(thanks|thank you)\b",
    "goodbye": r"^(bye|goodbye)\b",
    "identity": r"\b(who are you|what are you)\b",
}
REPLIES = {
    "greet": "Hello! What would you like to know?",
    "thanks": "You're welcome!",
    "goodbye": "Goodbye!",
    "identity": "I'm a small question-answering chatbot prototype.",
}


def detect_intent(text):
    lowered = text.lower().strip()
    for intent, pattern in INTENTS.items():
        if re.search(pattern, lowered):
            return intent
    return "factoid_question"


class DialogueManager:
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.last_entity = None

    def handle(self, text):
        intent = detect_intent(text)
        if intent != "factoid_question":
            return {"reply": REPLIES[intent], "details": {"intent": intent}}
        question = text.strip()
        # Follow-up such as "and its currency?" reuses the last KB entity
        if self.last_entity and re.search(r"\b(its|it)\b", question.lower()):
            question = f"{question} {self.last_entity}"
        result = self.pipeline.answer(question)
        self.last_entity = result.get("entity", self.last_entity)
        reply = result["answer"] or "Sorry, I don't know that yet."
        return {"reply": reply, "details": {"intent": intent, **result}}
