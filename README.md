# Mahabharata RAG Chatbot

An interactive chatbot that lets you ask questions about the **Mahabharata** epic and get answers grounded in the original text — using a fully local, privacy-preserving AI stack.

> Text source: [K.M. Ganguli's English translation](https://www.sacred-texts.com/hin/maha/index.htm) (public domain)

---

## Overview

This project implements a **Retrieval-Augmented Generation (RAG)** pipeline:

```
User question
      │
      ▼
┌─────────────────────┐
│  FAISS Vector Store │  ← pre-built index of Mahabharata passages
│  (similarity search)│
└────────┬────────────┘
         │  top-k relevant passages (context)
         ▼
┌─────────────────────┐
│   Ollama LLM        │  ← runs locally on your machine (no cloud API needed)
│  (granite3.1-dense) │
└────────┬────────────┘
         │  streaming answer
         ▼
┌─────────────────────┐
│   Streamlit UI      │  ← browser-based chat interface
└─────────────────────┘
```

Chat history is persisted in a local **SQLite** database so conversations survive page reloads.

---

## Features

| Feature | Detail |
|---|---|
| Local inference | All AI runs on your machine via Ollama — no API keys, no data sent to the cloud |
| RAG grounding | Answers are drawn from the actual Mahabharata text, not hallucinated |
| Streaming replies | Tokens stream in real time for a responsive feel |
| Session history | Per-tab conversation history stored in SQLite |
| Configurable | Key settings controlled via environment variables |
| Dev Container | One-click GitHub Codespaces / VS Code dev container included |

---

## Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| Python | 3.10 + | 3.11 recommended (matches dev container) |
| [Ollama](https://ollama.com) | latest | Must be running before starting the app |
| `nomic-embed-text` | — | Ollama embedding model |
| `granite3.1-dense` | latest | Ollama chat LLM |

### Pull the required Ollama models

```bash
ollama pull nomic-embed-text
ollama pull granite3.1-dense:latest
```

Verify Ollama is running:

```bash
ollama list        # should show both models
curl http://localhost:11434   # should return "Ollama is running"
```

---

## Installation

### 1 — Clone the repository

```bash
git clone https://github.com/vharis/Mahabharata.git
cd Mahabharata
```

### 2 — Create a virtual environment (recommended)

```bash
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate.bat     # Windows
```

### 3 — Install dependencies

```bash
pip install -r requirements.txt
```

---

## Running Locally

```bash
streamlit run Chat.py
```

Open the URL shown in the terminal (default: `http://localhost:8501`) and start chatting.

---

## Configuration

All settings have sensible defaults. Override any of them by setting environment variables **before** running the app, or by creating a `.env` file (see below).

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server endpoint |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Ollama model used for embeddings |
| `LLM_MODEL` | `granite3.1-dense:latest` | Ollama model used for chat |
| `VECTOR_STORE_PATH` | `Mahabhararta_KMGanguli` | Directory containing the FAISS index |
| `CHAT_HISTORY_DB` | `sqlite:///chat_history.db` | SQLAlchemy connection string for history |
| `TOP_K_RESULTS` | `5` | Number of passages retrieved per query |

### Example: using a different LLM

```bash
export LLM_MODEL=llama3.2:latest
streamlit run Chat.py
```

### Using a `.env` file

Create `.env` in the project root (it is git-ignored by default):

```dotenv
OLLAMA_BASE_URL=http://localhost:11434
LLM_MODEL=granite3.1-dense:latest
EMBEDDING_MODEL=nomic-embed-text
TOP_K_RESULTS=5
```

> **Note:** Python-dotenv is not loaded automatically. If you want `.env` support, add `from dotenv import load_dotenv; load_dotenv()` at the top of `Chat.py` and `pip install python-dotenv`.

---

## Project Structure

```
Mahabharata/
├── Chat.py                    # Main application (RAG pipeline + Streamlit UI)
├── requirements.txt           # Python dependencies
├── chat_history.db            # SQLite chat history (auto-created on first run)
├── Mahabhararta_KMGanguli/    # Pre-built FAISS vector index
│   ├── index.faiss
│   └── index.pkl
└── .devcontainer/
    └── devcontainer.json      # VS Code / GitHub Codespaces dev container config
```

---

## Running in GitHub Codespaces / Dev Container

The repository ships with a `.devcontainer` configuration for VS Code and GitHub Codespaces.

1. Open the repository in GitHub Codespaces or VS Code with the **Dev Containers** extension.
2. The container will automatically install all Python dependencies.
3. The Streamlit app starts automatically and port `8501` is forwarded to your browser.

> **Important:** Ollama does **not** run inside the dev container. You need a reachable Ollama instance — either on your local machine (use `OLLAMA_BASE_URL=http://host.docker.internal:11434`) or a hosted Ollama server.

---

## How It Works — Step by Step

1. **Indexing (pre-built)**: The Mahabharata text was split into overlapping chunks, embedded with `nomic-embed-text`, and stored in a FAISS index under `Mahabhararta_KMGanguli/`.

2. **Retrieval**: When a user submits a question, the app embeds the question with the same model and searches the FAISS index for the `TOP_K_RESULTS` most semantically similar passages.

3. **Generation**: The retrieved passages (context) plus the conversation history and the question are assembled into a prompt and sent to the Ollama LLM, which streams a grounded answer back to the UI.

4. **History**: Every turn is saved to a SQLite database keyed by a per-tab UUID, so follow-up questions benefit from prior context.

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `Failed to initialize resources` on startup | Ollama not running | `ollama serve` (or start the Ollama desktop app) |
| `model not found` error | Model not pulled | `ollama pull <model-name>` |
| Slow first response | Model cold-start | Normal; subsequent queries are faster once the model is loaded |
| Empty or off-topic answers | Query too broad or no matching passages | Rephrase the question with more specific names/events |

---

## Contributing

Questions, bug reports, and pull requests are welcome.

- **Issues / PRs**: [github.com/vharis/Mahabharata](https://github.com/vharis/Mahabharata)
- **Email**: vharis@gmail.com

---

## Acknowledgements

- [K.M. Ganguli](https://en.wikipedia.org/wiki/Kisari_Mohan_Ganguli) for the landmark English translation of the Mahabharata.
- [Ollama](https://ollama.com/) for making local LLM inference accessible.
- [LangChain](https://langchain.com/) for the RAG orchestration framework.
- [Streamlit](https://streamlit.io/) for the rapid UI layer.
