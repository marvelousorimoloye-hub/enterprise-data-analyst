# Enterprise AI Data Analyst

LangGraph multi-agent system: natural-language question -> SQL/CSV query -> verified answer + visualization.

## Phase status

- [x] Phase 0 — Foundation (this scaffold): state schema, read-only DB config, Langfuse wiring, audit log schema
- [ ] Phase 1 — Single-source SQL happy path
- [ ] Phase 2 — Reliability loop (validator + retry + cost estimation)
- [ ] Phase 3 — Schema scale (Pinecone RAG) + data access control
- [ ] Phase 4 — CSV / multi-source federation (DuckDB)
- [ ] Phase 5 — Visualization
- [ ] Phase 6 — Multi-turn conversation
- [ ] Phase 7 — Enterprise hardening pass
- [ ] Phase 8 — Productionization

## Layout

```
app/
  config.py         # env config, read-only DB role, row cap / timeout settings
  state.py          # LangGraph StateGraph state schema (TypedDict)
  observability.py  # Langfuse init + node tracing wrapper
  audit.py          # audit log record schema + writer (fills in as phases add data)
  graph.py          # StateGraph wiring — nodes + edges
  nodes/            # one file per agent node, currently stubs
  main.py           # FastAPI entrypoint
```

Every node is a stub in this phase. Nodes get real logic starting Phase 1.
Read-only DB role, tracing, and audit log schema are decided now (Phase 0)
so no later phase has to retrofit them onto an already-built agent.
