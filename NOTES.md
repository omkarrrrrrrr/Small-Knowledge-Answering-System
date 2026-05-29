# Design Notes — Verdant Leaf Tea Co. Knowledge System

## Three Biggest Design Choices

### 1. TF-IDF over a vector store
I chose a built-in TF-IDF retriever (no external dependencies) instead of
a vector store like Chroma or Pinecone. For 20 facts the quality difference
is negligible, and this means the system runs with a single `pip install`
and no background server. Trade-off: TF-IDF is purely lexical — it misses
paraphrases. With more time I'd swap in a light embedding model (e.g.
`sentence-transformers/all-MiniLM-L6-v2`) to catch "what's your most
expensive product?" matching against facts about "price" and "₹".

### 2. Two-stage rules layer (keyword + semantic)
Rules fire in two passes:
  a. A fast keyword scan catches obvious cases (e.g. "cure", "Lipton") without
     spending an LLM call.
  b. A semantic LLM call catches paraphrases ("Will this tea fix my insomnia?"
     doesn't contain the keyword "cure" but still violates the health rule).
This keeps common cases cheap while remaining robust. The descriptions of why
a rule fired come entirely from the editable `rules.toml`, so a non-technical
editor can change the user-facing message without touching any code.

### 3. Data-driven, swappable knowledge sets (Task C)
`VerdantLeafAssistant` takes an optional `knowledge_dir` parameter. Any
folder containing a `facts.md` and `rules.toml` following the same schema
becomes a fully functional, independent assistant with zero code changes.
This means a product manager can ship a new assistant for a different brand
by creating two plain-text files — no engineers required for the content
layer.

---

## What I'd Change with More Time

- **Embeddings-based retrieval**: Replace TF-IDF with `sentence-transformers`
  for semantic matching. Would require ~50 lines of change in `retrieve()`.

- **Streaming responses**: Use Anthropic's streaming API so answers appear
  word-by-word in the CLI rather than after a delay.

- **Confidence scoring**: If the top retrieved fact has a similarity below a
  threshold, respond "I don't have that in my knowledge base" proactively,
  before even calling the LLM — reducing hallucination risk further.

- **Conversation memory**: Currently stateless. Adding a short rolling history
  (last 3 turns) would let users ask follow-up questions naturally.

- **Simple web UI**: A lightweight FastAPI + HTMX page would make the system
  accessible without a terminal — still consistent with the brief's "one rough
  page is fine" guidance.

- **Automated rule regression tests**: A small pytest suite asserting that each
  never-rule fires on known bad inputs and passes on known safe ones.

---

## Assumptions Made

- "Factual knowledge" means individual assertable sentences, not paragraphs.
  This made chunking trivial and deterministic.
- The brief says "any LLM API" — I used Anthropic Claude (Sonnet 4) throughout,
  including for the semantic rule check, to keep the dependency surface small.
- I interpreted the stretch task ("callable tool") as a Python class with a
  clean `ask()` method rather than an HTTP endpoint, which fits the time budget
  and the "another program could invoke it" requirement.
