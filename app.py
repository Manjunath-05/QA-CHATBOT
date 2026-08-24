"""
app.py
------
Streamlit front-end for the QA/chatbot prototype.

Run with:  streamlit run app.py
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from pipeline import QAPipeline          # noqa: E402
from dialogue_manager import DialogueManager  # noqa: E402

st.set_page_config(page_title="QA / Chatbot Prototype", page_icon="🤖")
st.title("🤖 QA & Chatbot Prototype")
st.caption(
    "IR-based factoid QA + Knowledge-Base QA + simple dialogue management. "
    "Try: *'Who created Python?'*, *'Where is Mount Everest located?'*, "
    "*'hello'*, *'who are you'*."
)

with st.sidebar:
    st.header("Settings")
    backend = st.radio(
        "Factoid extractor backend",
        options=["rule", "transformer"],
        index=0,
        help=(
            "'rule' = offline spaCy NER heuristic (no internet/model download). "
            "'transformer' = Hugging Face distilbert QA model (needs internet "
            "the first time, to download the model)."
        ),
    )
    if st.button("Reset conversation"):
        st.session_state.clear()

    st.divider()
    st.subheader("Knowledge sources")
    st.markdown(
        "- **Passage corpus**: `data/passages.json` (IR retrieval)\n"
        "- **Knowledge base**: `data/kb.json` (structured facts)\n"
    )


@st.cache_resource(show_spinner="Loading QA pipeline...")
def load_dialogue_manager(extractor_backend: str) -> DialogueManager:
    pipeline = QAPipeline(extractor_backend=extractor_backend)
    return DialogueManager(pipeline)


dm = load_dialogue_manager(backend)

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hi! Ask me anything, or say hello."}
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("details"):
            with st.expander("Details"):
                st.json(msg["details"])

user_input = st.chat_input("Type your question...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    result = dm.handle(user_input)

    with st.chat_message("assistant"):
        st.markdown(result["reply"])
        if result.get("details"):
            with st.expander("Details"):
                st.json(result["details"])

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["reply"],
        "details": result.get("details"),
    })
