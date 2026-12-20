# RAG Packages — Historical Assessment Notes

> **Historical record only — not documentation.** The `README.md` files and
> the current source code are the source of truth for how these packages
> work today.

Design outcomes recorded during original development (2026) that still
describe the implementation:

- Ingestion is transactional: a document and its chunks are inserted in one
  SQLite transaction, so failures never leave orphaned rows. Re-adding
  unchanged content replaces the entry (content-hash document ID) instead of
  duplicating it.
- Chunk IDs are SHA-256 hashes of document ID + chunk index.
- Search paths return fresh result structs per call and score zero-norm
  queries as 0 (no divide-by-zero panics).
- Search combines embedding, thresholded cosine similarity, optional MMR
  re-ranking, and token-budget context expansion.
- The `raghttp` layer exposes the same operations as JSON endpoints so
  WASM/browser clients never need SQLite or filesystem access.

## Known scale limit (by design)

An untagged `Store.Search` loads all chunk embeddings into memory
(≈ chunks × dimensions × 4 bytes). This is acceptable for the intended
single-user, < 100K-chunk personal scale; the upgrade path is a vector index
(e.g. `sqlite-vec`) or pre-filtering by tags.

## API changes that happened during development

- `AddDocument`, `Count`, `Search`, and friends take a `context.Context`
  (cancellation and deadlines propagate end to end).
- `raghttp.New` requires a per-request timeout duration.
- The connector exposes `ListDocuments` (the earlier "explore" naming was
  folded into it).
- Document tags became a metadata list (`DocMetadata.Tags`) filtered with OR
  logic on search; the earlier single client-wide tag scope was removed.

The query-generation and scoring prompts in `workflow.go` intentionally use
a 1 = best … 10 = worst scale.
