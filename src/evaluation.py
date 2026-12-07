"""Evaluation scripts for the Agentic RAG system.

Reports three metric families (this directly addresses the open question in the
project card about how to measure faithfulness / hallucination without a
clinician in the loop):

1. Retrieval precision / recall
   - Compares the document sources the agent retrieved against a hand-labelled
     set of relevant sources in eval/eval_dataset.json.

2. Faithfulness (grounding)
   - Reuses the agent's own LLM-as-judge faithfulness score (0..1): how much of
     the answer is directly supported by the retrieved passages.

3. Hallucination rate
   - Fraction of answered questions that contain at least one unsupported claim
     (i.e. the agent raised a "potentially unsupported claim" flag) OR whose
     faithfulness falls below a threshold.

Run:
    python -m src.evaluation
"""
from __future__ import annotations

import json
from pathlib import Path

from src import config
from src.ingest import load_index
from src.rag_agent import build_agent

EVAL_FILE = config.PROJECT_ROOT / "eval" / "eval_dataset.json"
FAITHFULNESS_HALLUCINATION_CUTOFF = 0.6


def _prf(retrieved: set, relevant: set):
    """Return (precision, recall) for a single question."""
    if not relevant:
        # No relevant sources expected (out-of-scope question): precision is the
        # only meaningful signal; reward retrieving little/nothing.
        precision = 1.0 if not retrieved else 0.0
        return precision, 1.0
    true_pos = len(retrieved & relevant)
    precision = true_pos / len(retrieved) if retrieved else 0.0
    recall = true_pos / len(relevant)
    return precision, recall


def run_evaluation():
    dataset = json.loads(Path(EVAL_FILE).read_text(encoding="utf-8"))
    vectorstore = load_index()
    agent = build_agent(vectorstore)

    rows = []
    print(f"\nRunning evaluation on {len(dataset)} question(s)...\n")

    for i, item in enumerate(dataset, 1):
        question = item["question"]
        relevant = set(item.get("relevant_sources", []))

        result = agent.invoke({"query": question})

        retrieved = {s["source"] for s in result.get("sources", [])}
        precision, recall = _prf(retrieved, relevant)

        faithfulness = result.get("faithfulness", 0.0)
        confidence = result.get("confidence", 0.0)
        has_unsupported = any(
            f.startswith("Potentially unsupported claim") for f in result.get("flags", [])
        )
        hallucinated = has_unsupported or faithfulness < FAITHFULNESS_HALLUCINATION_CUTOFF

        rows.append(
            {
                "precision": precision,
                "recall": recall,
                "faithfulness": faithfulness,
                "confidence": confidence,
                "hallucinated": hallucinated,
            }
        )

        print(f"[{i}/{len(dataset)}] {question}")
        print(f"      retrieved={sorted(retrieved)}")
        print(f"      precision={precision:.2f} recall={recall:.2f} "
              f"faithfulness={faithfulness:.2f} confidence={confidence:.2f} "
              f"hallucinated={hallucinated}\n")

    n = len(rows)
    avg = lambda key: sum(r[key] for r in rows) / n if n else 0.0
    halluc_rate = sum(1 for r in rows if r["hallucinated"]) / n if n else 0.0

    print("=" * 60)
    print("AGGREGATE RESULTS")
    print("=" * 60)
    print(f"Retrieval precision (avg): {avg('precision'):.3f}")
    print(f"Retrieval recall    (avg): {avg('recall'):.3f}")
    print(f"Faithfulness        (avg): {avg('faithfulness'):.3f}")
    print(f"Confidence          (avg): {avg('confidence'):.3f}")
    print(f"Hallucination rate       : {halluc_rate:.3f}  "
          f"(answers with an unsupported claim or faithfulness < "
          f"{FAITHFULNESS_HALLUCINATION_CUTOFF})")
    print("=" * 60)

    return rows


if __name__ == "__main__":
    run_evaluation()
