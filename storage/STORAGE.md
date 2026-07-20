# Storage layout (Enhanced_Index_GraphRAG)

All runtime artifacts are written under this project's `storage/` (not the parent monorepo).

## Directories

| Path | Purpose |
|------|---------|
| `storage/lightrag/` | LightRAG NanoVectorDB + GraphML indexes |
| `storage/schema_cache/` | Cached ISI / schema induction results |
| `storage/vector_index/` | LlamaIndex vector indexes (if persisted) |

## LightRAG directory naming

Pattern:

```text
{data_type}_{schema_tag}_{mode}[_simmerge_t{thr}_{text_mode}]
```

Examples:

| Method | Example directory |
|--------|-------------------|
| LightRAG naive | `ENR_lightrag_default_naive` |
| LightRAG mix | `ENR_lightrag_default_mix` |
| ISI (ratio=0.5) | `ENR_isi_r50_mix` |
| SER (thr=0.9, name_desc) | `ENR_lightrag_default_mix_simmerge_t0_90_name_desc` |
| ISI+SER | `ENR_isi_r50_mix_simmerge_t0_90_name_desc` |

`data_type` values: `ENR`, `TST`, `TST_FULL`.

## Backend

- Vector store: **nano-vectordb** (`vdb_chunks.json`, `vdb_entities.json`, `vdb_relationships.json`)
- Graph: `graph_chunk_entity_relation.graphml`
- Optional Neo4j: `python scripts/export_to_neo4j.py --graphml <path> ...`
