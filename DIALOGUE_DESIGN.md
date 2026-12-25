# Dialogue design

| Intent | Trigger | Action |
|---|---|---|
| greet | starts with hi / hello / hey | fixed greeting |
| thanks | contains thanks / thank you | fixed reply |
| goodbye | starts with bye / goodbye | fixed reply |
| identity | "who are you", "what are you" | describes the bot |
| factoid_question | anything else | knowledge base, then retrieval and extraction |

Context: the last knowledge-base entity is remembered, so "What is its currency?"
after a question about Japan is answered for Japan.

Limits: intents are matched with regular expressions, and only one entity is remembered.
