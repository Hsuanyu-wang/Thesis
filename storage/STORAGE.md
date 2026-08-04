# Storage layout (Enhanced_Index_GraphRAG)

All runtime artifacts are written under this project's `storage/` (not the parent monorepo).  
**Clone 後不必預先放任何 storage**；有 `Data/` 即可從頭建圖。若已有既跑索引，可選還原以跳過建圖。

## Directories (created on demand)

| Path | Purpose | Used by handover mainline? |
|------|---------|----------------------------|
| `storage/lightrag/` | LightRAG NanoVectorDB + GraphML indexes | **Yes** |
| `storage/schema_cache/` | Cached ISI / schema induction results | **Yes**（ISI） |
| `storage/vector_index/` | LlamaIndex vector indexes (if persisted) | No（對照方法） |
| `storage/graph_index/` | PropertyGraph indexes | No（擴充） |
| `storage/csr_graph/` | optional graph `.pkl` caches（擴充） | No（擴充） |

Empty type folders are **not** pre-created; they appear only when that path is first requested.

## LightRAG directory naming

Pattern:

```text
{data_type}_{schema_tag}_{mode}[_simmerge_t{thr}_{text_mode}][_fast_test]
```

Examples:

| Method | Example directory |
|--------|-------------------|
| Naive | `ENR_lightrag_default_naive` |
| LightRAG（mix mode） | `ENR_lightrag_default_mix` |
| ISI (ratio=0.5) | `ENR_isi_r50_mix` |
| SER (thr=0.9, name_desc) | `ENR_lightrag_default_mix_simmerge_t0_90_name_desc` |
| ISI+SER | `ENR_isi_r50_mix_simmerge_t0_90_name_desc` |

`data_type` values: `ENR`, `TST`, `TST_FULL`.

### ISI+SER 會產生兩個目錄（皆有效）

1. **Baseline**（無 simmerge 後綴）：ISI schema 建圖結果，例如 `ENR_isi_r50_mix`
2. **SER 副本**（含 `simmerge_…`）：自 baseline **複製**後做相似實體合併，評估讀此目錄

兩者都需要；SER 不會原地改壞 baseline。

## Backend

- Vector store: **nano-vectordb** (`vdb_chunks.json`, `vdb_entities.json`, `vdb_relationships.json`)
- Graph: `graph_chunk_entity_relation.graphml`

## 還原既有索引（例如舊 BIO → ENR）

`main_scripts.sh` 的 LightRAG（mix）會尋找：

```text
storage/lightrag/ENR_lightrag_default_mix/
```

若你有舊目錄 `BIO_lightrag_default_mix`，可：

```bash
# 目錄名 BIO → ENR，放到專案 storage 下
cp -r /path/to/BIO_lightrag_default_mix storage/lightrag/ENR_lightrag_default_mix
```

**可行條件**：目錄非空且含上述 graphml／vdb／kv 檔；embedding 模型與維度須與現行 `config.yml` 一致；語料須與現在的 `Data/ENR` 對應（程式只認目錄名，不驗證內容）。
