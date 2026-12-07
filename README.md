# 🩺 Explainable Agentic RAG System for Healthcare Document Assistance

> Generative AI Course (CSDS4004P) — Milestone project.
> Submitted by: Sheetal Bijalwan.

An **agentic Retrieval-Augmented Generation (RAG)** assistant that answers
natural-language medical questions over a set of healthcare documents. Unlike a
single-pass RAG pipeline, it reasons in explicit steps, cross-checks its
evidence, cites every source, and scores its own confidence — flagging
low-confidence or unsupported claims so the user knows when to be careful.

**100% open-source stack** — open-weight LLMs (Llama / Mistral / Gemma via
Groq's free API, or fully local via Ollama), HuggingFace embeddings, FAISS,
LangChain / LangGraph, and Streamlit. No proprietary models.

---

## What it does

Given a question, the agent runs a small LangGraph state machine:

```
decompose → retrieve → verify → generate → assess
```

| Step        | What happens |
|-------------|--------------|
| **decompose** | Breaks a complex / multi-part query into focused sub-questions (multi-step reasoning). |
| **retrieve**  | Pulls the most relevant chunks from a FAISS vector index for each sub-question. |
| **verify**    | Cross-checks that the retrieved evidence is on-topic and sufficient. |
| **generate**  | Writes an answer grounded **strictly** in the retrieved passages, with inline citations `[S1]`, `[S2]`. |
| **assess**    | An LLM-as-judge scores faithfulness; combined with retrieval relevance into a confidence score + hallucination flags. |

The UI shows the **answer, cited source excerpts, a confidence score, the
agent's reasoning trace**, and any **flags**.

---

## Project structure

```
GenAI project/
├── app.py                     # Streamlit UI
├── requirements.txt
├── .env.example               # copy to .env and add your free Groq key
├── data/documents/            # synthetic healthcare docs (guidelines, drug sheets, discharge summary)
├── eval/eval_dataset.json     # labelled Q&A for evaluation
├── vectorstore/               # FAISS index (created by the ingest step)
└── src/
    ├── config.py              # env-driven config + LLM / embedding factories
    ├── ingest.py              # load → chunk → embed → build FAISS index
    ├── rag_agent.py           # the LangGraph agentic RAG pipeline
    └── evaluation.py          # retrieval precision/recall, faithfulness, hallucination rate
```

---

## Setup (Windows / PowerShell)

### 1. Create a virtual environment and install dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Add your free LLM key
Get a **free** key at <https://console.groq.com/keys>, then:
```powershell
Copy-Item .env.example .env
notepad .env      # paste your GROQ_API_KEY
```

> **Prefer no API at all?** Install [Ollama](https://ollama.com), run
> `ollama pull llama3.1`, and set `LLM_PROVIDER=ollama` in `.env`. Everything
> then runs fully locally.

### 3. Build the vector index (one time)
```powershell
python -m src.ingest
```
The first run downloads the small open-source embedding model
(`all-MiniLM-L6-v2`, ~90 MB) and builds `vectorstore/`.

### 4. Run the app
```powershell
streamlit run app.py
```

---

## Command-line usage

Ask a single question without the UI:
```powershell
python -m src.rag_agent "What is the target INR for a patient on warfarin?"
```

---

## Evaluation

```powershell
python -m src.evaluation
```

This runs the agent over `eval/eval_dataset.json` and reports:

- **Retrieval precision / recall** — did it retrieve the right documents?
  (compared against hand-labelled relevant sources)
- **Faithfulness** — how much of each answer is directly supported by the
  retrieved passages (the LLM-as-judge score).
- **Hallucination rate** — fraction of answers containing an unsupported claim
  or falling below a faithfulness cutoff.

### On measuring faithfulness / hallucination (the open question in the project card)

This project uses a **reference-free, LLM-as-judge** approach, which is the most
practical option when no clinician is available to annotate:

1. **Faithfulness is measured against the retrieved context, not against ground
   truth.** The judge only asks "is this claim supported by the passages the
   system actually used?" This needs no gold answer and no domain expert.
2. **Hallucination = an unsupported claim.** The `assess` step already lists
   claims it cannot verify from the context; the evaluation counts any answer
   with such a claim as a hallucination.
3. **Retrieval precision/recall uses lightweight labels** (which *source files*
   are relevant per question) — fast to annotate yourself without clinical
   expertise.
4. The dataset includes an **out-of-scope question** ("ibuprofen dose for a
   child") to check that the system correctly says *"the documents do not
   provide this information"* instead of making something up.

This mirrors what frameworks like **RAGAS** do (faithfulness, answer relevance,
context precision/recall) but is kept simple and dependency-light so it runs on
the course dataset within time constraints. RAGAS can be dropped in later for
cross-validation.

---

## Tuning

Edit `.env`:

| Variable | Meaning |
|----------|---------|
| `GROQ_MODEL` | open-weight model served by Groq, e.g. `qwen/qwen3.8-27b`, `openai/gpt-oss-20b` (fast), `openai/gpt-oss-120b` (quality). List yours with `curl https://api.groq.com/openai/v1/models -H "Authorization: Bearer $GROQ_API_KEY"` |
| `TOP_K` | passages retrieved per sub-question (default 4) |
| `CONFIDENCE_THRESHOLD` | below this, answers are flagged low-confidence (default 0.45) |
| `EMBEDDING_MODEL` | any sentence-transformers model |

---

## Adding your own documents

Drop `.txt` or `.pdf` files into `data/documents/` and re-run
`python -m src.ingest`.

---

## ⚠️ Disclaimer

All bundled documents are **synthetic** and created for this course project.
This system is a learning demo and **must not be used for real medical
decision-making.**
