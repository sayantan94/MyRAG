# MyRAG — Design & Build Plan

**Status:** Design complete · implementation starting
**Date:** 2026-06-04
**Platform:** AWS (self-built components, not managed Bedrock Knowledge Bases)
**Author:** Sayantan Bhowmik

> This document is both the engineering design spec **and** an interview study sheet. Each major
> section ends with a **🎤 Soundbite** — a crisp, defensible verbal answer for a system-design round.

---

## Table of contents

1. [Problem & use case](#1-problem--use-case)
2. [Conceptual foundations](#2-conceptual-foundations-the-why)
3. [System architecture](#3-system-architecture)
4. [Ingestion pipeline](#4-ingestion-pipeline-offline)
5. [Chunking strategy](#5-chunking-strategy)
6. [Tables, charts & figures](#6-tables-charts--figures)
7. [Embeddings](#7-embeddings)
8. [Vector store & indexing](#8-vector-store--indexing)
9. [Retrieval (dense + sparse + hybrid)](#9-retrieval-dense--sparse--hybrid)
10. [Reranking](#10-reranking)
11. [Generation & synthesis](#11-generation--synthesis)
12. [Multi-tenancy](#12-multi-tenancy)
13. [Evaluation harness & criteria](#13-evaluation-harness--criteria)
14. [Scale, cost & production posture](#14-scale-cost--production-posture)
15. [AWS infrastructure](#15-aws-infrastructure)
16. [Repository structure](#16-repository-structure)
17. [Phased build plan](#17-phased-build-plan)
18. [Risks, limitations & v2](#18-risks-limitations--v2)
19. [Glossary](#19-glossary)

---

## 1. Problem & use case

### The use case: thematic screening across many filings

A user asks a question that must be answered by **searching across many companies' filings at once**:

- *"Which companies flagged supply-chain risk in their 2023 annual reports?"*
- *"What did large-cap tech say about AI regulation in 2023?"*
- *"Which companies mentioned rising interest rates as a material risk?"*

**Output:** a synthesized answer that
- **names the companies**,
- **cites the exact filing + section** for each claim,
- and is **honest about coverage**: *"Found in 7 of 50 filings searched."*

### Why this use case (interview value)

Thematic screening forces the hardest RAG problem — **recall**. The failure mode is *missing a
company that actually did flag the risk*. That makes recall, cross-document aggregation, and
citation integrity central, which is exactly what a staff-level interviewer probes.

### Corpus (MVP scope)

- **~30–50 S&P companies, 10-K filings, fiscal year 2023.**
- Sourced free from **SEC EDGAR** (public API).
- Big enough to make "screening across many docs" real; small enough to keep cost/iteration fast.

### 🎤 Soundbite
*"It's a thematic-screening RAG over SEC 10-Ks: the user asks a cross-company question and gets a
synthesized, cited answer that's honest about coverage. I chose screening because it stresses
recall — missing a company is the failure — which is the hardest and most interesting part of RAG."*

---

## 2. Conceptual foundations (the "why")

This section is the study sheet for the conceptual questions a RAG interview opens with.

### 2.1 What is RAG, and when do you use it?

**RAG = Retrieval-Augmented Generation.** Retrieve relevant chunks from an external corpus, put
them in the prompt, and have an LLM generate a **grounded** answer.

**Use RAG when** knowledge is **large** (won't fit in context), **changing over time** (new filings),
and you need **grounding + citations** (must show *where* an answer came from), especially when
**hallucination is costly** (financial/legal/medical).

**Use alternatives when:**

| Approach | Best when | Why not RAG |
|---|---|---|
| **Long context** (stuff docs in prompt) | Small corpus (fits ~200K tokens), one-off | Infra overhead unneeded; but cost/latency balloon and "lost in the middle" hurts at scale |
| **Fine-tuning** | Change *behavior/style/format* or teach a skill | Bakes knowledge in → stale, can't cite, hallucination risk stays |
| **Tool / API calls** | Answer is a **live structured lookup** (price, balance) | RAG retrieves text; a real-time number should come from an API |
| **Agents** | Multi-step reasoning + actions | RAG is usually a *tool inside* an agent, not a competitor |

They **compose**: fine-tune for behavior, RAG for knowledge, tools for live data, agent to orchestrate.

**🎤 Soundbite:** *"RAG for knowledge that's large, changing, and needs citation. Fine-tuning
changes behavior, not facts. Long context for small corpora. Tools for live structured data. They compose."*

### 2.2 Semantic search vs. RAG

**Semantic search is the retrieval step only** — embed query, find nearest chunks, **return them**.
**RAG = semantic search + generation** — feed those chunks to an LLM that writes a grounded answer.

```
Semantic search:  query → embed → kNN → [chunks]              ← stops here (returns a list)
RAG:              query → embed → kNN → [chunks] → LLM → "cited answer"  (returns prose)
```

If a workflow only needs to **surface the right documents**, use **semantic search alone** — cheaper,
faster, no hallucination. Add the **G** only when you need synthesized prose, not a list.

**🎤 Soundbite:** *"Semantic search is the retrieval half; RAG is retrieval plus an LLM generating a
grounded answer. If you just need to find the right documents, stop at retrieval — you add generation
only when you need synthesized prose."*

### 2.3 Is memory RAG?

Memory is a **capability**; RAG is a **technique**. A memory system has two paths:

| Path | Step | Is it RAG? |
|---|---|---|
| **Write** | extract facts → embed → store | ❌ No (ingestion/extraction) |
| **Read** | embed query → retrieve relevant facts → generate | ✅ Yes — this is RAG |

Long-term memory's *read path* is RAG over a corpus of *facts about the user* instead of documents.
Short-term memory (a context buffer) and structured memory (key-value facts) are **not** RAG.

**🎤 Soundbite:** *"The read path of long-term memory is RAG; the write path — extracting and storing
facts — is ingestion, not RAG. Memory is a capability; RAG is one way to implement its long-term form."*

### 2.4 What is fine-tuning?

Continuing to train a pre-trained model on your own examples so its **weights** change — permanently
altering **behavior**, not injecting query-time facts. Good for **style/tone/format** and **narrow
skills**; bad for **knowledge** (goes stale, can't cite). Modern practice favors **LoRA / PEFT**
(train tiny adapter layers, freeze the base model) because it's cheap.

**🎤 Soundbite:** *"Fine-tuning changes how a model behaves; RAG changes what it knows at query time.
Tune for form/tone/skill; use RAG for large or changing knowledge. LoRA makes tuning cheap by
training adapters instead of touching base weights."*

### 2.5 What are embeddings?

A model that maps text → a fixed-length vector (e.g. 1024 numbers) where **distance = semantic
similarity**. Similar meanings land close together (cosine similarity near 1), even with no shared
words. This is what enables **semantic search** beyond keyword matching.

- Same embedding model **must** be used for corpus and query (vectors from different models aren't comparable).
- Embedding models have a **context limit** (~8K tokens for Titan) → **this is why we chunk**.
- Embeddings ≠ the LLM: a small/cheap model makes embeddings; the big LLM only runs at the end.

**🎤 Soundbite:** *"An embedding maps text to a vector where distance equals semantic similarity. RAG
embeds corpus and query with the same model, then nearest-neighbor search finds meaning-matched
passages — which is why it beats keyword search, and why chunking exists (embedding context limits)."*

---

## 3. System architecture

Two decoupled paths — a critical talking point (offline indexing vs. online serving).

```
┌──────────────────────────── INGESTION (offline, async, replayable) ────────────────────────────┐
│  EDGAR API → S3 (raw 10-K)                                                                       │
│      → Parser (HTML → clean text + tables, split on Item sections)                               │
│      → Chunker (section-aware, ~512 tok, overlap, tables atomic, metadata-tagged)               │
│      → Bedrock Titan embeddings (batched)                                                        │
│      → OpenSearch Serverless (bulk index: vector + text + metadata)                              │
└─────────────────────────────────────────────────────────────────────────────────────────────────┘

┌──────────────────────────── QUERY (online, stateless, scalable) ────────────────────────────────┐
│  user question                                                                                  │
│      → Query understanding (extract filters: year/sector) + embed query                         │
│      → Hybrid retrieval (dense kNN + BM25), metadata-filtered, tenant-scoped                     │
│           ├─ shared public index                                                                │
│           └─ tenant private index   (tenant_id enforced server-side)                            │
│      → Merge → Rerank (Cohere Rerank) → top 5–8                                                  │
│      → Bedrock Claude synthesis (cite every claim, state coverage, refuse if absent)            │
│      → Response: answer + sources + "searched N, found in M"                                     │
└─────────────────────────────────────────────────────────────────────────────────────────────────┘

┌──────────────────────────── EVAL (offline, CI-able) ────────────────────────────────────────────┐
│  golden Q&A set → retrieval metrics (recall@k, nDCG, MRR) + LLM-as-judge (faithfulness, cites)  │
└─────────────────────────────────────────────────────────────────────────────────────────────────┘
```

### 🎤 Soundbite
*"Two decoupled paths: an async, replayable ingestion path that turns raw filings in S3 into indexed
chunks, and a stateless online query path that does hybrid retrieval, reranking, and cited synthesis.
Decoupling lets each scale independently and lets me re-index from S3 without touching serving."*

---

## 4. Ingestion pipeline (offline)

```
EDGAR → S3 (raw 10-K) → parse → chunk → embed → bulk-index into OpenSearch
```

**Design principles:**
- **Async & event-driven:** S3 upload (or tenant upload) → triggers an indexing job (Lambda/Batch). The query path never waits on indexing.
- **Replayable:** raw filings live in S3 as **source of truth**, so we can re-chunk / re-embed (new model, new chunk size) by replaying — never re-fetch from EDGAR.
- **Idempotent doc IDs:** `hash(tenant + source_url + chunk_no)` so re-runs don't create duplicates.
- **Bulk indexing:** use the OpenSearch `_bulk` API, not one doc at a time (throughput).
- **Embedding is the bottleneck & main cost** → batch Bedrock calls.

**Steps:**
1. **Fetch** — EDGAR API by ticker/CIK → download 10-K (HTML/txt) → store raw in S3 (`s3://.../raw/{ticker}/{year}/10-K.html`).
2. **Parse** — strip HTML; split on the standard **Item** structure (Item 1A Risk Factors, Item 7 MD&A, Item 8 Financials, …); extract tables separately.
3. **Chunk** — section-aware (see §5).
4. **Embed** — Titan v2 per chunk (batched).
5. **Index** — bulk write `{vector, text, metadata}` to OpenSearch.

---

## 5. Chunking strategy

**Why chunk:** embedding models have a context limit, and one vector for a 100-page doc is
meaningless mush. Chunk size is a **precision vs. context-cost** tradeoff.

**Strategy:**
- **Section-aware splitting** — respect the 10-K Item structure; never blend Risk Factors with MD&A.
- **~512 tokens per chunk, ~50 token overlap** — overlap prevents losing meaning at boundaries.
- **Tables are atomic** — never split a table mid-row (see §6).
- **Every chunk tagged** with metadata: `tenant_id, ticker, company, fiscal_year, section, content_type, source_url`.

**Decision to discuss:** smaller chunks → higher retrieval precision but more chunks and risk of
losing context; larger chunks → more context per hit but noisier embeddings and higher token cost.
**We will A/B chunk size against the eval harness** rather than guess.

### 🎤 Soundbite
*"I chunk section-aware at ~512 tokens with overlap, keep tables atomic, and tag every chunk with
metadata. Chunk size trades precision against context cost, so I treat it as a tunable and A/B it
against the eval harness instead of guessing."*

---

## 6. Tables, charts & figures

The hardest problem in financial-document RAG. Flattening a table to text destroys row/column
meaning, and dense embeddings are weak on exact numbers.

**Approaches (cheap → sophisticated):**
1. **Structure-preserving extraction → Markdown/HTML.** SEC HTML has `<table>` tags; extract to
   Markdown so structure survives. LLMs read Markdown tables well. **Our default.**
2. **Table summarization.** Generate a natural-language summary of each table, **embed the summary**
   for retrieval, but **keep the original table** to hand the LLM at generation time. Retrieve on
   prose, compute on structure.
3. **Multimodal / vision models** (charts, scanned PDFs). Render the page as an image; use a
   vision-capable model (Claude on Bedrock) to extract/describe. **Deferred to v2.**
4. **Specialized parsers** — AWS Textract, Unstructured, LlamaParse (the "buy" option).

**Principles:**
- Store each table as its **own atomic chunk**, `content_type=table`, with `section`/`table_title`.
- **Hybrid search** (BM25) catches exact figures/labels dense retrieval misses.
- **Retrieve to find the table; let the LLM read the *original* structured table to answer** — never
  make the model do arithmetic on a paraphrase.

### 🎤 Soundbite
*"Flattening tables destroys row/column meaning and embeddings are weak on numbers, so I preserve
structure as Markdown, keep tables atomic, and lean on hybrid search for figures. The advanced move
is to embed an LLM-generated table summary for retrieval but feed the original table to the model for
the answer. Charts are images — that's multimodal, which I scope as v2."*

---

## 7. Embeddings

- **Model:** Amazon Bedrock **Titan Text Embeddings v2** (selectable 256 / 512 / **1024** dims).
- **Distance:** cosine similarity.
- **Same model for corpus and query** (non-negotiable).
- **Dimension is a cost/quality knob:** higher dims capture more nuance but cost more storage and
  slow search. Start at 1024; can drop to 512/256 if eval recall holds.
- **Alternative considered:** Cohere Embed (also on Bedrock) — would benchmark against Titan.

---

## 8. Vector store & indexing

### 8.1 Why OpenSearch Serverless (and not DynamoDB)

Vector retrieval is *"find the k closest vectors out of millions"* — it needs an **ANN
(approximate nearest neighbor) index**. DynamoDB is key-value with **no native ANN index**, so it
can't do efficient kNN. OpenSearch has the **k-NN plugin (HNSW)** *and* BM25 *and* metadata
filtering in one engine — exactly what hybrid, filtered, multi-tenant retrieval needs.

> A **vector database** = a store with an ANN index for fast similarity search. That's the defining feature.

### 8.2 Storage layers (3 stores)

| Store | Holds | Why |
|---|---|---|
| **S3** | Raw 10-K filings (source of truth) | Cheap, durable; always keep originals to re-chunk/re-embed |
| **OpenSearch Serverless** | Embedding vectors + chunk text + metadata | ANN (kNN) + BM25 + filtering in one |
| **DynamoDB** (control plane) | Tenant config, accounts, query logs, job status | Fast key-value for operational data — **not** vectors |

OpenSearch stores **chunk text alongside its vector**, so one retrieval call returns both the match
and the text to feed the LLM (no second lookup).

### 8.3 The index document (schema / mapping)

Each indexed document is indexed **three ways at once** — this is what makes filtered hybrid search work:

```json
{
  "vector": [0.021, -0.34, ...],   // 1024-dim → HNSW kNN index (dense/semantic)
  "text": "Our reliance on third-party manufacturers...",  // → BM25 inverted index (sparse/keyword)
  "tenant_id": "shared-public",    // keyword → filter (enforced server-side)
  "ticker": "AAPL",                // keyword → filter
  "company": "Apple Inc.",
  "fiscal_year": 2023,             // integer → filter / range
  "section": "Item 1A Risk Factors", // keyword → filter
  "content_type": "text",          // text | table
  "source_url": "https://sec.gov/..." // for citations
}
```

### 8.4 ANN index algorithms (the scale story)

| Algorithm | What it is | Use when |
|---|---|---|
| **Flat** | Brute force, exact | Tiny corpus (<~100K); recall must be perfect |
| **HNSW** | Multi-layer navigable graph; ~O(log n), high recall, **RAM-hungry** | Real-time, corpus fits RAM — **our MVP** |
| **IVF** | k-means partitions space into cells; search only nearest cells (`nprobe`) | Large scale, memory-constrained |
| **PQ** (Product Quantization) | **Compression**, not search — splits vectors, replaces sub-vectors with centroid IDs (~10–60× smaller, lossy) | Billions of vectors, memory is the bottleneck |
| **IVF-PQ** | Partition **+** compress | Billion-scale; pair with full-vector rerank to recover recall |
| **HNSW-PQ** | Graph **+** compress | Want HNSW recall but cut its RAM cost |

**HNSW knobs:** `m` (links/node), `ef_construction` (build quality), `ef_search` (query breadth) —
each trades recall vs. speed/memory.

**OpenSearch engines:** **Lucene** (HNSW, simplest — MVP), **nmslib** (HNSW), **FAISS** (HNSW **+**
IVF **+** PQ + quantization — the engine you pick for scale).

**Scale plan:** start on **HNSW** for the MVP; as the corpus grows to many tenants × thousands of
filings, switch the FAISS engine to **IVF-PQ** (or HNSW + quantization) to control memory/cost —
**validating every step against the eval harness** (quantization is only free if recall stays above bar).

### 🎤 Soundbite
*"Vectors go in a store with an ANN index — OpenSearch here — because retrieval is nearest-neighbor
search, not a key lookup, which is why DynamoDB doesn't fit. HNSW is a graph you navigate: best
recall/latency but RAM-hungry. IVF partitions with k-means; PQ compresses vectors orthogonally. At
scale you combine them — IVF-PQ on the FAISS engine — and I'd move there only when memory, not
recall, becomes the constraint, validated against eval."*

---

## 9. Retrieval (dense + sparse + hybrid)

### 9.1 The two families

| | **Sparse (BM25)** | **Dense (embeddings)** |
|---|---|---|
| Represents | Word-overlap, mostly-zero vocab vector | Compact meaning vector (kNN) |
| Wins on | Exact terms, IDs, acronyms, numbers, **clause/citation references** | Paraphrase, synonyms, concepts |
| Fails on | Synonyms / paraphrase (vocab mismatch) | Exact strings; out-of-domain jargon |
| Cost / explainability | Cheap, instant, explainable | Needs embedding model; opaque |

### 9.2 When to use which

- **Dense** — natural-language, conceptual queries; wording differs from source.
- **Sparse** — exact tokens carry meaning; precision on specific strings critical (legal/financial
  identifiers like *"Section 10(b)," "Rule 144A," "Material Adverse Effect"* — where dense can
  dangerously blur *10(b)* vs *10(a)*).
- **Hybrid** — run both, fuse with **RRF (Reciprocal Rank Fusion)**. Gets dense's recall **and**
  sparse's exact-term precision.

### 9.3 Our choice: hybrid

SEC queries mix **concepts** (*"supply-chain risk"* → dense) with **exact terms** (*tickers, "Item 1A,"
dollar figures, "fiscal 2023"* → sparse). For a **screening** use case, recall is what we can't lose,
so hybrid is the right call. Metadata filters (`fiscal_year`, `sector`) applied **before** kNN.

Worth name-dropping: **learned sparse (SPLADE)** blends both; **two-stage retrieval** (wide hybrid
recall → rerank for precision) is the pattern we use.

### 🎤 Soundbite
*"Sparse is exact-term matching (BM25); dense is semantic matching (embeddings). Dense for paraphrase,
sparse when precise identifiers dominate — legal/financial. I went hybrid with RRF fusion because SEC
queries mix concepts and exact terms, and for screening, recall is what you can't afford to lose."*

---

## 10. Reranking

**Two-stage retrieval:**

```
query
  → STAGE 1 RETRIEVE (cheap, high recall): hybrid search → ~50 candidates   [bi-encoder]
  → STAGE 2 RERANK   (expensive, high precision): cross-encoder scores → top 5–8
  → LLM synthesis
```

- **Bi-encoder** (retrieval): query and chunk embedded **separately**, compared by cosine — fast
  (precomputed) but approximate.
- **Cross-encoder** (rerank): feeds **query + chunk together** into a model → a true relevance score.
  Accurate but expensive, so only run on the top ~50, not the whole corpus.

**Why it matters:** bi-encoder retrieval is approximate (the best chunk is often ranked #8), and LLMs
suffer **"lost in the middle"** (they attend best to the start of context). Reranking pulls the best
chunk to the top, where the LLM actually uses it. It's the **recall→precision bridge**.

**In the multi-tenant bridge model, reranking does extra work:** it **merges** the shared-public and
tenant-private result sets (which have non-comparable raw scores) onto **one common relevance scale**,
so a highly relevant private note can correctly outrank a so-so public chunk — no hand-tuned index weighting.

**On AWS:** **Cohere Rerank** via Bedrock (managed). Self-built alternative: a cross-encoder
(`bge-reranker`) on a SageMaker endpoint — a build-vs-buy aside.

### 🎤 Soundbite
*"Reranking is stage two of two-stage retrieval: cheap bi-encoder retrieval casts a wide net for
recall, then an expensive cross-encoder reranks the top ~50 for precision and beats 'lost in the
middle' by putting the best chunk first. In my multi-tenant bridge it also merges shared-public and
tenant-private results onto one relevance scale."*

---

## 11. Generation & synthesis

- **Model:** Amazon Bedrock **Claude**.
- **Prompt contract (strict):**
  - **Cite every claim** to a retrieved chunk (filing + section).
  - **State coverage** honestly: *"searched N filings, found in M."*
  - **Refuse / say "not found"** when the answer isn't in retrieved context — no guessing.
  - Mark citations `[public]` / `[private]` so tenants see provenance.
- **Hallucination control on numbers:** answer from the *original* table/chunk text, never from a paraphrase.

---

## 12. Multi-tenancy

### 12.1 Tenant model

A **tenant = a customer firm**. Every tenant queries the **shared public SEC filings** **and** has
its **own private documents** (internal research, their own filings) that **no other tenant may ever see**.
Isolation is a hard **security** requirement, not a nicety.

### 12.2 Isolation model: **Bridge (C)** — chosen

| Model | Description | Tradeoff |
|---|---|---|
| **Pool (A)** | Shared index + `tenant_id` filter | Cheapest, scales to many tenants; isolation only as strong as the filter |
| **Silo (B)** | Index per tenant | Strong isolation, easy per-tenant cost/deletion; cost scales with tenant count |
| **Bridge (C)** ✅ | **Pool the shared public filings; silo each tenant's private docs** | Best-of-both; matches the use case exactly |

**Mapping to OpenSearch:**
- **Shared public filings** → one common index (`tenant_id: "shared-public"`), built once, read by all.
- **Tenant-private docs** → per-tenant index (`filings-private-<tenant>`) — physical isolation.

### 12.3 Security: enforce `tenant_id` server-side

- The tenant scope is derived from the **authenticated identity** (e.g. JWT/IAM), **never** from a
  client-supplied parameter. A forgotten or client-trusted filter = **cross-tenant data leak**.
- Query fans out to: shared index (no tenant filter) **+** the caller's private index only.
- Results merged and reranked together (§10).

### 🎤 Soundbite
*"I use a bridge model: shared public filings in one common index, each tenant's private docs in an
isolated per-tenant index. The query reads the shared index plus only the caller's private index, and
tenant scope comes from the authenticated identity — never a client parameter — because a trusted-from-client
filter is a cross-tenant leak waiting to happen. Reranking merges both sources onto one relevance scale."*

---

## 13. Evaluation harness & criteria

RAG fails in **two distinct places**, so we evaluate both. The eval harness runs as a **script /
CI gate** so every change (chunk size, embedding model, reranker) is **measured, not guessed**.

### 13.1 Retrieval quality — *did we fetch the right chunks?*

Built on a **golden set** of ~30–50 questions, each labeled with which filing/section *should* answer.

- **Recall@k** — fraction of should-be-retrieved chunks in top-k. **The critical metric** (screening = recall).
- **Precision@k / MRR / nDCG** — are the right chunks ranked high (does reranking help)?

### 13.2 Generation quality — *given good chunks, is the answer good?*

Scored by **LLM-as-judge** (Claude on Bedrock) on a defined rubric:

- **Faithfulness / groundedness** — every claim traceable to a retrieved chunk. *Pass = 0 unsupported claims.*
- **Citation correctness** — do cited sources actually support the claim?
- **Answer relevance** — does it address the question asked?
- **Coverage honesty** — correct "found in M of N"; no invented companies.

### 13.3 Ship-quality criteria (the bar)

| Metric | Target |
|---|---|
| Retrieval Recall@10 | ≥ 0.85 |
| Faithfulness (judge) | ≥ 0.90 |
| Citation correctness | ≥ 0.95 |
| Answer relevance | ≥ 0.85 |

### 13.4 Regression harness

Eval is a repeatable script: change a parameter → re-run → compare. The **"I A/B'd chunk size and
recall moved X→Y"** story is the single most impressive thing to demo in a system-design round.

### 🎤 Soundbite
*"I evaluate retrieval and generation separately because RAG fails in both. Retrieval: recall@k, MRR,
nDCG against a labeled golden set — recall is the one I watch, because screening fails by omission.
Generation: LLM-as-judge on faithfulness, citation correctness, relevance, and coverage honesty,
each with a defined pass bar. It runs as a regression gate so I measure the impact of every change."*

---

## 14. Scale, cost & production posture

- **Ingestion:** S3 event → Lambda/Batch → parse → batched Bedrock embeddings → OpenSearch **bulk**
  index. Async, replayable from S3, idempotent doc IDs.
- **Serving:** API Gateway → Lambda/Fargate (FastAPI) → hybrid retrieve + rerank → Claude. Stateless,
  horizontally scalable.
- **Multi-tenant:** bridge model; `tenant_id` enforced server-side.
- **Cost/latency levers:**
  - **Embedding dimension** (1024 → 512/256 if recall holds).
  - **Quantization / PQ** (int8/binary) — 4–32× memory cut.
  - **HNSW `ef_search`**, IVF `nprobe` — recall vs. latency.
  - **Rerank top-N** — fewer candidates = cheaper/faster.
  - **Query caching** for frequent questions.
  - **Batched embedding** calls (the main ingest cost).
- **Observability:** query logs in DynamoDB; latency, recall, cost dashboards; per-tenant cost attribution.

---

## 15. AWS infrastructure

| Concern | Service |
|---|---|
| Raw document store | **Amazon S3** |
| Vector + keyword + metadata | **Amazon OpenSearch Serverless** |
| Embeddings | **Amazon Bedrock** — Titan Text Embeddings v2 |
| Reranking | **Cohere Rerank** via Bedrock |
| Synthesis LLM | **Amazon Bedrock** — Claude |
| Control plane (tenant config, logs) | **Amazon DynamoDB** |
| Ingestion compute | **AWS Lambda** / **AWS Batch** |
| Serving compute | **API Gateway** + **Lambda** / **Fargate** |
| AuthN/Z (tenant identity) | **Amazon Cognito** / IAM + JWT |
| IaC | **Terraform** or **AWS CDK** |
| Secrets | **AWS Secrets Manager** |
| Observability | **CloudWatch** |

**Managed alternatives considered (build-vs-buy talking point):** **Bedrock Knowledge Bases**
(fully managed RAG) and **Amazon Kendra** (managed semantic search). We **build the components
ourselves** to own every tradeoff; we'd benchmark against these as baselines.

---

## 16. Repository structure

```
MyRAG/
├── README.md
├── docs/
│   └── DESIGN.md                 ← this file
├── infra/                        ← Terraform/CDK: S3, OpenSearch, IAM, Bedrock access, DynamoDB
├── src/myrag/
│   ├── config.py                 ← settings, AWS clients
│   ├── ingest/                   ← EDGAR fetch, parse, chunk, embed, index
│   │   ├── edgar.py
│   │   ├── parse.py
│   │   ├── chunk.py
│   │   ├── embed.py
│   │   └── index.py
│   ├── retrieve/                 ← query embed, hybrid search, rerank, tenant scoping
│   │   ├── hybrid.py
│   │   └── rerank.py
│   ├── generate/                 ← prompt assembly, Claude call, citation formatting
│   │   └── synthesize.py
│   ├── eval/                     ← golden set, retrieval metrics, LLM-judge, regression runner
│   │   ├── golden_set.jsonl
│   │   ├── retrieval_metrics.py
│   │   └── judge.py
│   └── api/                      ← FastAPI /query endpoint + CLI
│       ├── app.py
│       └── cli.py
└── tests/
```

Each module is independently testable (retrieval testable without generation; eval without the API).

---

## 17. Phased build plan

Built component-by-component so each is understood before moving on. Each phase ends with something
runnable and a checkpoint.

### Phase 0 — Foundations
- Repo, `src/myrag` skeleton, `config.py`, AWS client wiring, dependency setup, test harness.
- IaC stubs in `infra/` (S3 bucket, OpenSearch Serverless collection, IAM roles, Bedrock access).
- **Checkpoint:** `pytest` runs; AWS clients authenticate.

### Phase 1 — Ingestion: fetch & store
- `ingest/edgar.py`: pull a handful of 10-Ks by ticker → store raw in S3.
- **Checkpoint:** raw filings in S3.

### Phase 2 — Ingestion: parse & chunk
- `ingest/parse.py` (HTML → clean text + tables, Item-section split) and `ingest/chunk.py`
  (section-aware, ~512 tok, overlap, tables atomic, metadata).
- **Checkpoint:** a filing → well-formed, metadata-tagged chunks; unit tests on chunk boundaries.

### Phase 3 — Embeddings & indexing
- `ingest/embed.py` (Titan v2, batched) and `ingest/index.py` (OpenSearch mapping with `knn_vector`
  + `text` + filterable metadata; bulk index; idempotent IDs).
- **Checkpoint:** chunks embedded and searchable in OpenSearch; can run a raw kNN query.

### Phase 4 — Retrieval
- `retrieve/hybrid.py` (dense kNN + BM25, RRF fusion, metadata filters) and `retrieve/rerank.py`
  (Cohere Rerank, merges sources).
- **Checkpoint:** a question → relevant ranked chunks; eyeball quality.

### Phase 5 — Generation
- `generate/synthesize.py` (prompt contract: cite, state coverage, refuse-if-absent; Claude call;
  citation formatting).
- **Checkpoint:** end-to-end single-tenant answer with citations + coverage statement.

### Phase 6 — Multi-tenancy (bridge)
- Per-tenant private indexes; shared public index; server-side `tenant_id` enforcement; fan-out +
  merge; tenant identity from auth.
- **Checkpoint:** two tenants; private docs provably isolated (negative test: tenant A cannot retrieve tenant B's doc).

### Phase 7 — Evaluation harness
- Golden set (~30–50 Q&A) ; `eval/retrieval_metrics.py` (recall@k, MRR, nDCG); `eval/judge.py`
  (LLM-as-judge rubric); regression runner reporting against the §13.3 bar.
- **Checkpoint:** one command prints the metrics table; meets/misses targets visibly.

### Phase 8 — API & demo
- `api/app.py` (FastAPI `/query`) + `api/cli.py` for demos.
- **Checkpoint:** curl/CLI a thematic question → cited answer.

### Phase 9 — Scale & polish (as time allows)
- FAISS engine + IVF-PQ/quantization experiment (measured vs. eval); query cache; cost dashboard;
  IaC hardening; managed-baseline benchmark (Bedrock KB / Kendra).

---

## 18. Risks, limitations & v2

- **Charts / scanned PDFs** — text parsing can't read images. **v2: multimodal extraction (Claude vision / Textract).**
- **Table numeric reasoning** — embeddings weak on numbers; mitigated by hybrid + atomic table chunks + answering from original table.
- **Recall ceiling on screening** — a company using very different wording may be missed; mitigated by hybrid + reranking + honest coverage reporting (and measured by recall@k).
- **Cost at scale** — embedding + OpenSearch RAM dominate; levers in §14.
- **Cross-tenant leakage** — the highest-severity risk; mitigated by server-side `tenant_id`, per-tenant indexes, and a negative isolation test in CI.

---

## 19. Glossary

- **ANN** — Approximate Nearest Neighbor; fast similarity search trading a little recall for speed.
- **BM25** — classic sparse/keyword ranking (term overlap, rarity-weighted).
- **Bi-encoder** — embeds query and doc separately; fast, approximate (retrieval).
- **Cross-encoder** — scores query+doc together; accurate, expensive (reranking).
- **HNSW** — graph-based ANN index; high recall, RAM-hungry.
- **IVF** — partition-based ANN (k-means cells, `nprobe`).
- **PQ** — Product Quantization; lossy vector compression for memory.
- **LoRA / PEFT** — parameter-efficient fine-tuning (train adapters, freeze base).
- **RRF** — Reciprocal Rank Fusion; combines ranked lists for hybrid search.
- **Recall@k** — fraction of relevant items in the top-k results.
- **Lost in the middle** — LLMs attend best to the start of context; motivates reranking.
- **Tenant** — an isolated customer; here, a firm with private docs + shared public filings.
- **Bridge model** — multi-tenant isolation that pools shared data and silos private data.
