# MyRAG — Multi-Tenant RAG over SEC Filings (AWS)

> A production-shaped Retrieval-Augmented Generation system that answers **thematic screening
> questions across many companies' SEC filings** — e.g. *"Which companies flagged supply-chain
> risk in their 2023 annual reports?"* — with synthesized, **cited**, coverage-honest answers.

Built as a hands-on, interview-grade reference implementation: every component is hand-rolled
on AWS so the design tradeoffs (chunking, dense vs. sparse retrieval, reranking, multi-tenant
isolation, vector indexing at scale, evaluation) are explicit and defensible.

---

## What it does

Ask a thematic question over a corpus of 10-K filings. The system:

1. **Retrieves** the most relevant passages across *many* filings (hybrid dense + keyword search).
2. **Reranks** candidates for precision.
3. **Synthesizes** an answer with **inline citations** to the exact filing + section.
4. Is **honest about coverage** — *"found in 7 of 50 filings searched."*

It is **multi-tenant**: each customer (a "tenant") queries the shared public filings **plus**
their own private documents, which no other tenant can ever see.

## Architecture at a glance

```
INGESTION (offline, async, replayable)
  EDGAR API → S3 (raw 10-K) → parse → chunk → Bedrock embeddings → OpenSearch (bulk index)

QUERY (online, stateless, scalable)
  question → embed + filter → hybrid retrieve (dense kNN + BM25) → rerank → Claude synthesis → cited answer

EVAL (offline, CI-able)
  golden Q&A set → retrieval metrics (recall@k, nDCG) + LLM-as-judge (faithfulness, citations)
```

| Layer | Service |
|-------|---------|
| Raw document store (source of truth) | **Amazon S3** |
| Vector + keyword + metadata store | **Amazon OpenSearch Serverless** (HNSW kNN + BM25) |
| Embeddings | **Amazon Bedrock** — Titan Text Embeddings v2 |
| Reranking | **Cohere Rerank** (via Bedrock) |
| Synthesis LLM | **Amazon Bedrock** — Claude |
| Control plane (tenant config, logs) | **DynamoDB** |
| Compute | **Lambda / Fargate** (ingestion + serving) |
| IaC | **Terraform or CDK** |

## Multi-tenancy: the "bridge" isolation model

- **Shared public filings** → one common index, read by all tenants.
- **Each tenant's private docs** → isolated per-tenant index.
- `tenant_id` is enforced **server-side** on every query — never trusted from the client.
- Reranking merges shared + private results onto **one relevance scale**.

## Status

🚧 **Design complete, implementation in progress.** See [`docs/DESIGN.md`](docs/DESIGN.md) for the
full design, every architectural decision with its rationale, and the phased build plan.

## Why this exists

A learning + portfolio project to internalize RAG system design end-to-end on AWS — the kind of
system you should be able to whiteboard *and* defend under questioning. `docs/DESIGN.md` doubles
as a complete study sheet.
