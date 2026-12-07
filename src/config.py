"""Central configuration, loaded from the .env file.

Everything here is driven by environment variables so the project can switch
between the free hosted Groq backend (open-weight models) and a fully local
Ollama backend without touching the rest of the code.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Load variables from .env located at the project root (used for local runs).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _load_streamlit_secrets() -> None:
    """When deployed on Streamlit Cloud there is no .env file; the API key is
    provided through Streamlit's Secrets manager instead. Bridge those secrets
    into environment variables so the rest of this module works unchanged.
    Safe no-op when Streamlit (or a secrets file) is not available.
    """
    try:
        import streamlit as st

        for key in ("LLM_PROVIDER", "GROQ_API_KEY", "GROQ_MODEL",
                    "OLLAMA_MODEL", "OLLAMA_BASE_URL", "EMBEDDING_MODEL",
                    "TOP_K", "CONFIDENCE_THRESHOLD"):
            if not os.getenv(key) and key in st.secrets:
                os.environ[key] = str(st.secrets[key])
    except Exception:
        pass  # not running under Streamlit, or no secrets configured


_load_streamlit_secrets()

# --- Paths ---
DOCUMENTS_DIR = PROJECT_ROOT / "data" / "documents"
VECTORSTORE_DIR = PROJECT_ROOT / "vectorstore"

# --- LLM backend ---
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower().strip()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# --- Embeddings (open-source, runs locally) ---
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# --- Retrieval / confidence tuning ---
TOP_K = int(os.getenv("TOP_K", "4"))
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.45"))


def get_llm(temperature: float = 0.0):
    """Return a LangChain chat model for the configured provider.

    Temperature defaults to 0 because grounded, reproducible answers matter
    more than creativity for this use case.
    """
    if LLM_PROVIDER == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=OLLAMA_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=temperature,
        )

    # Default: Groq (free hosted API serving open-weight models).
    if not GROQ_API_KEY or GROQ_API_KEY == "your_groq_api_key_here":
        raise RuntimeError(
            "GROQ_API_KEY is not set. Copy .env.example to .env and add a free key "
            "from https://console.groq.com/keys  (or set LLM_PROVIDER=ollama)."
        )

    from langchain_groq import ChatGroq

    return ChatGroq(
        api_key=GROQ_API_KEY,
        model=GROQ_MODEL,
        temperature=temperature,
    )


def get_embeddings():
    """Return the open-source embedding model (runs locally, no API cost)."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
