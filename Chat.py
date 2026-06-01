"""
Mahabharata RAG Chatbot
-----------------------
A Retrieval-Augmented Generation (RAG) chatbot built on:
  - Ollama  : local LLM + embedding inference
  - FAISS   : vector similarity search over the K.M. Ganguli translation
  - LangChain: RAG chain orchestration with session-aware chat history
  - Streamlit: interactive web UI

Environment variables (all optional, sensible defaults provided):
  OLLAMA_BASE_URL   - Ollama server endpoint  (default: http://localhost:11434)
  EMBEDDING_MODEL   - Embedding model name    (default: nomic-embed-text)
  LLM_MODEL         - Chat LLM model name     (default: granite3.1-dense:latest)
  VECTOR_STORE_PATH - FAISS index directory   (default: Mahabhararta_KMGanguli)
  CHAT_HISTORY_DB   - SQLite connection string (default: sqlite:///chat_history.db)
  TOP_K_RESULTS     - Number of chunks to retrieve per query (default: 5)
"""

import os
import uuid

import streamlit as st
from langchain_community.chat_message_histories import SQLChatMessageHistory
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_ollama import ChatOllama, OllamaEmbeddings

# ---------------------------------------------------------------------------
# Configuration – read from environment with safe defaults
# ---------------------------------------------------------------------------
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
LLM_MODEL = os.getenv("LLM_MODEL", "granite3.1-dense:latest")
VECTOR_STORE_PATH = os.getenv("VECTOR_STORE_PATH", "Mahabhararta_KMGanguli")
CHAT_HISTORY_DB = os.getenv("CHAT_HISTORY_DB", "sqlite:///chat_history.db")
TOP_K_RESULTS = int(os.getenv("TOP_K_RESULTS", "5"))

# ---------------------------------------------------------------------------
# Prompt template – includes {context} so retrieved passages reach the LLM
# ---------------------------------------------------------------------------
PROMPT_TEMPLATE = """
You are a knowledgeable assistant specialising in the Mahabharata epic, \
based on the K.M. Ganguli English translation.

Use ONLY the retrieved passages below to answer the question.
If the answer is not contained in the context, respond with:
"I don't have enough information to answer that from the Mahabharata text."

Answer in clear, concise bullet points.

Context:
{context}

Chat history (for follow-up awareness):
{history}

Question: {question}

Answer:
"""


# ---------------------------------------------------------------------------
# Cached resource loaders – Streamlit re-runs the script on every interaction;
# @st.cache_resource ensures heavy objects (embeddings, LLM) are created once.
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading vector store…")
def load_vector_store() -> FAISS:
    """Load the pre-built FAISS index from disk."""
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_BASE_URL)
    # allow_dangerous_deserialization is required by FAISS for pickle-based indexes;
    # safe here because the index is generated from our own trusted pipeline.
    return FAISS.load_local(
        VECTOR_STORE_PATH, embeddings, allow_dangerous_deserialization=True
    )


@st.cache_resource(show_spinner="Connecting to LLM…")
def load_llm() -> ChatOllama:
    """Instantiate the Ollama chat model."""
    return ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL)


# ---------------------------------------------------------------------------
# RAG helpers
# ---------------------------------------------------------------------------

def retrieve_context(vector_store: FAISS, query: str, k: int = TOP_K_RESULTS) -> str:
    """Return the top-k relevant passages as a single string."""
    docs = vector_store.search(query=query, k=k, search_type="similarity")
    return "\n\n".join(doc.page_content for doc in docs)


def get_session_history(session_id: str) -> SQLChatMessageHistory:
    """Return a SQLite-backed message history scoped to *session_id*."""
    return SQLChatMessageHistory(session_id, CHAT_HISTORY_DB)


def build_runnable(llm: ChatOllama) -> RunnableWithMessageHistory:
    """Compose the full RAG chain: prompt → LLM → parser, wrapped with history."""
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    rag_chain = prompt | llm | StrOutputParser()

    # RunnableWithMessageHistory injects past messages under {history} automatically
    return RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="question",
        history_messages_key="history",
    )


def stream_response(runnable, session_id: str, question: str, context: str):
    """Generator that streams LLM output tokens for use with st.write_stream."""
    yield from runnable.stream(
        {"question": question, "context": context},
        config={"configurable": {"session_id": session_id}},
    )


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Mahabharata Chatbot",
    page_icon="📖",
    layout="centered",
)
st.title("📖 MAHABHARATA Chatbot v0.2")
st.caption(
    "Powered by Ollama · LangChain · FAISS  |  "
    "Text: K.M. Ganguli's English translation"
)

# --- Initialise resources (errors shown inline so the app degrades gracefully) ---
try:
    vector_store = load_vector_store()
    llm = load_llm()
except Exception as exc:
    st.error(
        f"**Startup error:** {exc}\n\n"
        f"Make sure Ollama is running at `{OLLAMA_BASE_URL}` and both "
        f"`{EMBEDDING_MODEL}` and `{LLM_MODEL}` models are pulled."
    )
    st.stop()

runnable = build_runnable(llm)

# --- Per-tab session state ---
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "session_id" not in st.session_state:
    # UUID ensures each browser tab gets an isolated chat history in the DB
    st.session_state.session_id = str(uuid.uuid4())

# --- Render conversation so far ---
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# --- Handle new input ---
query = st.chat_input("Ask your Mahabharata question…")

if query:
    # Persist and display the user turn
    st.session_state.chat_history.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    # Retrieve relevant Mahabharata passages for the query
    context = retrieve_context(vector_store, query)

    # Stream the assistant reply
    with st.chat_message("assistant"):
        response = st.write_stream(
            stream_response(runnable, st.session_state.session_id, query, context)
        )

    # Persist the assistant turn for display on the next rerun
    st.session_state.chat_history.append({"role": "assistant", "content": response})
