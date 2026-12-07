"""The Explainable Agentic RAG pipeline, built with LangGraph.

The agent runs as a small state machine with explicit, inspectable steps so
that every answer comes with a reasoning trace, cited source passages, and a
confidence score:

    decompose -> retrieve -> verify -> generate -> assess

- decompose : break a complex query into focused sub-questions (multi-step reasoning)
- retrieve  : pull relevant chunks from FAISS for each sub-question
- verify    : cross-check that the retrieved evidence is relevant and sufficient
- generate  : write an answer grounded strictly in the retrieved passages, with citations
- assess    : LLM-as-judge faithfulness check -> confidence score + hallucination flags
"""
from __future__ import annotations

import json
import re
from typing import List, TypedDict

from langgraph.graph import END, START, StateGraph

from src import config


# --------------------------------------------------------------------------- #
# Agent state
# --------------------------------------------------------------------------- #
class AgentState(TypedDict, total=False):
    query: str
    sub_questions: List[str]
    sources: List[dict]           # deduped passages: {id, source, text, score}
    context: str                  # assembled, numbered context given to the LLM
    answer: str
    retrieval_confidence: float
    faithfulness: float
    confidence: float
    flags: List[str]
    reasoning_trace: List[str]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _parse_json(text: str, fallback):
    """Best-effort extraction of a JSON object/array from an LLM response."""
    text = text.strip()
    # Strip ```json ... ``` fences if present.
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    try:
        return json.loads(text)
    except Exception:
        match = re.search(r"(\{.*\}|\[.*\])", text, flags=re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except Exception:
                pass
    return fallback


def _similarity(distance: float) -> float:
    """Convert an FAISS L2 distance into a 0-1 similarity (higher = closer)."""
    return 1.0 / (1.0 + float(distance))


# --------------------------------------------------------------------------- #
# Node factories (closures capture the vectorstore + llm)
# --------------------------------------------------------------------------- #
def _make_decompose(llm):
    def decompose(state: AgentState) -> AgentState:
        query = state["query"]
        prompt = (
            "You are a clinical research assistant. Break the user's question into "
            "1 to 4 focused sub-questions that should each be answered from the "
            "documents. If the question is already simple, return it unchanged as a "
            "single item.\n"
            "Return ONLY a JSON array of strings.\n\n"
            f"Question: {query}"
        )
        resp = llm.invoke(prompt).content
        subs = _parse_json(resp, fallback=[query])
        if not isinstance(subs, list) or not subs:
            subs = [query]
        subs = [str(s) for s in subs][:4]

        trace = [
            "STEP 1 - Query decomposition",
            f"  Broke the query into {len(subs)} sub-question(s):",
            *[f"    {i+1}. {s}" for i, s in enumerate(subs)],
        ]
        return {"sub_questions": subs, "reasoning_trace": trace}

    return decompose


def _make_retrieve(vectorstore):
    def retrieve(state: AgentState) -> AgentState:
        seen = {}
        all_scores = []
        for sub in state["sub_questions"]:
            hits = vectorstore.similarity_search_with_score(sub, k=config.TOP_K)
            for doc, distance in hits:
                sim = _similarity(distance)
                all_scores.append(sim)
                key = (doc.metadata.get("source"), doc.page_content[:80])
                # Keep the best score if the same chunk is retrieved twice.
                if key not in seen or sim > seen[key]["score"]:
                    seen[key] = {
                        "source": doc.metadata.get("source", "unknown"),
                        "text": doc.page_content.strip(),
                        "score": round(sim, 3),
                    }

        sources = sorted(seen.values(), key=lambda d: d["score"], reverse=True)
        for i, s in enumerate(sources):
            s["id"] = f"S{i+1}"

        retrieval_conf = round(sum(all_scores) / len(all_scores), 3) if all_scores else 0.0

        context = "\n\n".join(
            f"[{s['id']}] (source: {s['source']}, relevance: {s['score']})\n{s['text']}"
            for s in sources
        )

        trace = state.get("reasoning_trace", []) + [
            "STEP 2 - Retrieval (FAISS vector search)",
            f"  Retrieved {len(sources)} unique passage(s) across all sub-questions.",
            f"  Average retrieval relevance: {retrieval_conf}",
        ]
        return {
            "sources": sources,
            "context": context,
            "retrieval_confidence": retrieval_conf,
            "reasoning_trace": trace,
        }

    return retrieve


def _make_verify(llm):
    def verify(state: AgentState) -> AgentState:
        prompt = (
            "You are verifying whether the retrieved passages contain enough relevant "
            "evidence to answer the question. Consider whether the passages are on-topic "
            "and whether any of them conflict with each other.\n"
            'Return ONLY JSON: {"sufficient": true/false, "note": "<one short sentence>"}\n\n'
            f"Question: {state['query']}\n\n"
            f"Passages:\n{state['context'] or '(none)'}"
        )
        resp = llm.invoke(prompt).content
        verdict = _parse_json(resp, fallback={"sufficient": True, "note": "n/a"})
        sufficient = bool(verdict.get("sufficient", True))
        note = str(verdict.get("note", "")).strip()

        flags = []
        if not sufficient:
            flags.append("Retrieved evidence may be insufficient or off-topic for this query.")

        trace = state.get("reasoning_trace", []) + [
            "STEP 3 - Evidence verification (cross-check)",
            f"  Sufficient evidence: {sufficient}",
            f"  Note: {note}",
        ]
        return {"flags": flags, "reasoning_trace": trace}

    return verify


def _make_generate(llm):
    def generate(state: AgentState) -> AgentState:
        prompt = (
            "You are a careful healthcare document assistant. Answer the question using "
            "ONLY the information in the passages below. Follow these rules strictly:\n"
            "1. Cite the passage id (e.g. [S1], [S2]) after each claim you make.\n"
            "2. If the passages do not contain the answer, say clearly that the documents "
            "do not provide this information. Do NOT use outside knowledge.\n"
            "3. Be concise and factual.\n\n"
            f"Question: {state['query']}\n\n"
            f"Passages:\n{state['context'] or '(none)'}\n\n"
            "Answer:"
        )
        answer = llm.invoke(prompt).content.strip()

        trace = state.get("reasoning_trace", []) + [
            "STEP 4 - Grounded answer generation",
            "  Generated an answer constrained to the retrieved passages with inline citations.",
        ]
        return {"answer": answer, "reasoning_trace": trace}

    return generate


def _make_assess(llm):
    def assess(state: AgentState) -> AgentState:
        prompt = (
            "You are an impartial evaluator (LLM-as-judge). Given the CONTEXT passages and "
            "an ANSWER, decide how faithful the answer is to the context.\n"
            "A claim is 'supported' only if it can be directly verified from the context.\n"
            "Return ONLY JSON with this shape:\n"
            '{"faithfulness": <float 0..1>, "unsupported_claims": ["<claim>", ...]}\n\n'
            f"CONTEXT:\n{state['context'] or '(none)'}\n\n"
            f"ANSWER:\n{state['answer']}"
        )
        resp = llm.invoke(prompt).content
        judged = _parse_json(resp, fallback={"faithfulness": 0.5, "unsupported_claims": []})

        try:
            faithfulness = float(judged.get("faithfulness", 0.5))
        except Exception:
            faithfulness = 0.5
        faithfulness = max(0.0, min(1.0, faithfulness))
        unsupported = judged.get("unsupported_claims", []) or []

        retrieval_conf = state.get("retrieval_confidence", 0.0)
        # Final confidence blends evidence relevance with answer faithfulness.
        confidence = round(0.5 * retrieval_conf + 0.5 * faithfulness, 3)

        flags = list(state.get("flags", []))
        for claim in unsupported:
            flags.append(f"Potentially unsupported claim: {claim}")
        if confidence < config.CONFIDENCE_THRESHOLD:
            flags.append(
                f"Low confidence ({confidence} < {config.CONFIDENCE_THRESHOLD}). "
                "Treat this answer with caution."
            )

        trace = state.get("reasoning_trace", []) + [
            "STEP 5 - Faithfulness assessment (LLM-as-judge) + confidence",
            f"  Faithfulness score: {round(faithfulness, 3)}",
            f"  Retrieval confidence: {retrieval_conf}",
            f"  Final confidence: {confidence}",
            f"  Flags raised: {len(flags)}",
        ]
        return {
            "faithfulness": round(faithfulness, 3),
            "confidence": confidence,
            "flags": flags,
            "reasoning_trace": trace,
        }

    return assess


# --------------------------------------------------------------------------- #
# Build + run
# --------------------------------------------------------------------------- #
def build_agent(vectorstore, llm=None):
    """Compile the LangGraph agent. Pass a vectorstore (and optionally an llm)."""
    llm = llm or config.get_llm()

    graph = StateGraph(AgentState)
    graph.add_node("decompose", _make_decompose(llm))
    graph.add_node("retrieve", _make_retrieve(vectorstore))
    graph.add_node("verify", _make_verify(llm))
    graph.add_node("generate", _make_generate(llm))
    graph.add_node("assess", _make_assess(llm))

    graph.add_edge(START, "decompose")
    graph.add_edge("decompose", "retrieve")
    graph.add_edge("retrieve", "verify")
    graph.add_edge("verify", "generate")
    graph.add_edge("generate", "assess")
    graph.add_edge("assess", END)

    return graph.compile()


def answer_query(query: str, vectorstore=None, agent=None) -> AgentState:
    """Convenience: run the whole pipeline for a single query."""
    if agent is None:
        if vectorstore is None:
            from src.ingest import load_index

            vectorstore = load_index()
        agent = build_agent(vectorstore)
    return agent.invoke({"query": query})


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or "What is the target INR for a patient on warfarin?"
    result = answer_query(q)

    print("\n" + "=" * 70)
    print("QUESTION:", q)
    print("=" * 70)
    print("\nANSWER:\n", result["answer"])
    print(f"\nCONFIDENCE: {result['confidence']}")
    if result.get("flags"):
        print("\nFLAGS:")
        for f in result["flags"]:
            print("  -", f)
    print("\nSOURCES:")
    for s in result["sources"]:
        print(f"  [{s['id']}] {s['source']} (relevance {s['score']})")
    print("\nREASONING TRACE:")
    print("\n".join(result["reasoning_trace"]))
