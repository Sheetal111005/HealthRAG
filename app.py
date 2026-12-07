"""Streamlit UI for the Explainable Agentic RAG healthcare assistant.

Run:
    streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

from src import config
from src.ingest import load_index
from src.rag_agent import build_agent

st.set_page_config(page_title="Explainable Agentic RAG — Healthcare", page_icon="🩺", layout="wide")


@st.cache_resource(show_spinner="Loading vector index and agent...")
def get_agent():
    """Build the agent once and cache it across reruns."""
    vectorstore = load_index()
    agent = build_agent(vectorstore)
    return agent


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("About")
    st.markdown(
        "**Explainable Agentic RAG** for healthcare document assistance.\n\n"
        "Every answer is grounded in retrieved passages and comes with:\n"
        "- cited source excerpts\n"
        "- a confidence score\n"
        "- the agent's step-by-step reasoning trace\n"
        "- flags for low-confidence or unsupported claims"
    )
    st.divider()
    st.caption(f"LLM backend: `{config.LLM_PROVIDER}`")
    st.caption(
        f"Model: `{config.GROQ_MODEL if config.LLM_PROVIDER == 'groq' else config.OLLAMA_MODEL}`"
    )
    st.caption(f"Embeddings: `{config.EMBEDDING_MODEL}`")
    st.caption(f"Top-K: {config.TOP_K} | Confidence threshold: {config.CONFIDENCE_THRESHOLD}")
    st.divider()
    st.warning(
        "Demo on **synthetic** documents for a GenAI course. "
        "Not for real clinical use.",
        icon="⚠️",
    )

# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
st.title("🩺 Explainable Agentic RAG — Healthcare Document Assistant")

st.markdown(
    "Ask a question about the healthcare documents (clinical guidelines, drug "
    "information sheets, a discharge summary). The agent decomposes the query, "
    "retrieves evidence, verifies it, answers with citations, and scores its own confidence."
)

examples = [
    "What is the target INR range for a patient on warfarin, and which foods affect it?",
    "What is the first-line medication for type 2 diabetes and why is it preferred?",
    "Which blood pressure medications are contraindicated in pregnancy?",
    "What medications was the discharge-summary patient sent home on, and what follow-up was arranged?",
]
with st.expander("Example questions"):
    for ex in examples:
        st.markdown(f"- {ex}")

query = st.text_input(
    "Your medical question",
    placeholder="e.g. Compare the role of diet for a warfarin patient vs. hypertension management",
)
ask = st.button("Ask", type="primary")

if ask and query.strip():
    try:
        agent = get_agent()
    except Exception as e:
        st.error(f"Could not start the agent: {e}")
        st.stop()

    with st.spinner("The agent is reasoning over the documents..."):
        try:
            result = agent.invoke({"query": query.strip()})
        except Exception as e:
            st.error(f"Something went wrong while answering: {e}")
            st.stop()

    confidence = result.get("confidence", 0.0)
    flags = result.get("flags", [])

    # --- Answer ---
    st.subheader("Answer")
    st.markdown(result.get("answer", "_No answer produced._"))

    # --- Metrics row ---
    c1, c2, c3 = st.columns(3)
    c1.metric("Confidence", f"{confidence:.2f}")
    c2.metric("Faithfulness", f"{result.get('faithfulness', 0.0):.2f}")
    c3.metric("Retrieval relevance", f"{result.get('retrieval_confidence', 0.0):.2f}")

    if confidence < config.CONFIDENCE_THRESHOLD:
        st.error("⚠️ Low overall confidence — treat this answer with caution.")
    elif flags:
        st.warning("Some claims were flagged — see below.")
    else:
        st.success("Answer is grounded in the retrieved sources.")

    # --- Flags ---
    if flags:
        with st.expander(f"🚩 Flags ({len(flags)})", expanded=True):
            for f in flags:
                st.markdown(f"- {f}")

    # --- Source passages ---
    st.subheader("Source passages")
    for s in result.get("sources", []):
        with st.expander(f"[{s['id']}] {s['source']}  (relevance {s['score']})"):
            st.write(s["text"])

    # --- Reasoning trace ---
    with st.expander("🧠 Agent reasoning trace"):
        st.code("\n".join(result.get("reasoning_trace", [])), language="text")

    # --- Sub-questions ---
    with st.expander("Sub-questions the agent considered"):
        for i, sub in enumerate(result.get("sub_questions", []), 1):
            st.markdown(f"{i}. {sub}")

elif ask:
    st.info("Please type a question first.")
