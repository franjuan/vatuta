# RAG Subsystem Architecture (`vatuta[rag]`)

This document describes the architecture of Vatuta's optional **Knowledge Base & RAG** subsystem (`vatuta[rag]`).
For the core **Policy Checker** validation engine architecture, see
[Policy Checker Design](policy-checker/design.md).

> [!NOTE]
> The RAG subsystem was Vatuta's initial proof of concept (`vatuta update` and `vatuta ask`) and is distributed as the
> optional `vatuta[rag]` package extra so the core `vatuta` CLI and `vatuta-policy` Agent Skill remain lightweight.

## Component Diagram

```mermaid
graph TB
    subgraph CLI["CLI (Typer + Rich)"]
        UQ["User Query (vatuta ask)"]
        IC["Ingestion Command (vatuta update)"]
    end

    subgraph Agent["RAG Agent (LangGraph + DSPy)"]
        AG["Agent Router & ReAct Tools"]
        MCP["MCP Tool Runtime (Docker stdio / Streamable HTTP)"]
        LLM["Unified LLM Abstraction (LiteLLM)<br>Gemini · Claude · GPT · Bedrock · Local"]
        AG --> LLM
        AG --> MCP
    end

    subgraph Retrieval["Retrieval Layer (src/vatuta/rag/)"]
        RE["RAG Engine"]
        DM["Qdrant Document Manager"]
        RE --> DM
    end

    subgraph Storage["Storage Layer"]
        QD[("Qdrant<br>Hybrid Vector DB")]
        EN[("entities.json<br>Global Identities")]
        RW[("JSONL.gz<br>Raw Source Cache")]
    end

    subgraph Ingestion["Ingestion Layer (src/vatuta/sources/)"]
        EM["Entity Manager"]
        JR["Jira Source"]
        CF["Confluence Source"]
        SL["Slack Source"]
    end

    UQ --> AG
    IC --> Ingestion
    AG --> RE
    DM --> QD
    JR --> EM
    CF --> EM
    SL --> EM
    EM --> EN
    JR --> RW
    CF --> RW
    SL --> RW
    JR --> DM
    CF --> DM
    SL --> DM
```

## Layers Overview

| Layer | Components | Purpose |
| ----- | ---------- | ------- |
| **Ingestion** | Sources (`src/vatuta/sources/`) + Entity Manager + `QdrantDocumentManager` | Fetch, parse, resolve identities, chunk, and index documents |
| **Storage** | Qdrant (dense + BM25 sparse vectors) + JSONL cache + `entities.json` | Persistent hybrid vector index, checkpoints, and identity map |
| **Query** | `RAGEngine` + LangGraph `RAGAgent` + MCP tools + LiteLLM/DSPy | Dynamic routing, hybrid retrieval, external tool calls, and synthesis |

## Related Documentation

- [Integrations Guide](integrations.md) — Jira, Confluence, and Slack configuration.
- [Qdrant Setup](qdrant_setup.md) — Local Qdrant container lifecycle and hybrid search notes.
- [Entity Manager](entity_manager.md) — Cross-source user identity resolution.
- [Model Configuration](models.md) — LiteLLM provider abstraction and `router_backend` / `generator_backend` routing.
- [MCP Client Architecture](mcp.md) — Hardened Docker `stdio` and `streamable_http` MCP servers.
