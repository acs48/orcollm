# rag — Retrieval-Augmented Generation

A lightweight RAG stack for [orcollm](../README.md): extract → chunk → embed →
store in SQLite → search by cosine similarity with optional MMR re-ranking and
token-budget expansion. No database server, no external vector store — one
file, CGO/SQLite only.

The root [README](../README.md) covers where RAG fits in the system; this page
is the detailed reference for the `rag` package itself. For browser/WASM
access over HTTP see [raghttp](raghttp/README.md).

## Quick Start

```go
import (
	"context"
	"time"

	"github.com/acs48/orcollm/rag"
)

ctx := context.Background()

// 1. Embedding server (any OpenAI-compatible /v1/embeddings endpoint)
embedder := rag.NewEmbeddingClientWithTimeout(
	"http://127.0.0.1:8088", "nomic-embed-text", "", 15*time.Minute)

// 2. SQLite store (created on demand)
store, err := rag.NewStore("wiki.db")
if err != nil { /* handle */ }
defer store.Close()

// 3. Assemble the server
ragSrv, err := rag.NewRAGServer(embedder, store, rag.NewDefaultChunker(),
	rag.DefaultCosineSimilarity(), rag.DefaultMMRSelector())

// 4. Index a document: file path or http(s) URL, plus structured metadata
err = ragSrv.AddDocument(ctx, "docs/architecture.md", &rag.DocMetadata{
	Tags: []string{"wiki", "design"}, Author: "me", Version: "1.0",
})

// 5. Search — tags filter with OR logic, maxTokens expands context
results, err := ragSrv.Search(ctx, "how does ingestion work?", []string{"wiki"}, 4000)
for _, r := range results.Results {
	fmt.Printf("rank %d (sim %.3f) %s: %s...\n",
		r.Rank, r.Similarity, r.Chunk.Source, r.Chunk.Content)
}
```

## Architecture

```
┌──────────────────────────────────────────────────────┐
│              User code / orcollm Agent               │
└──────┬──────────────────┬──────────────────┬─────────┘
       │ Search()         │ ToolHandlers     │ RAGWorkflow
       ▼                  ▼                  ▼
┌──────────────────────────────────────────────────────┐
│                     rag.RAGServer                    │
│  extract → chunk → EmbedBatch  |  cosine → MMR →    │
│  token-budget expansion        |  tool/workflow glue │
└──────┬────────────────────────────────┬──────────────┘
       ▼                                ▼
┌──────────────┐               ┌──────────────────┐
│   *Store     │               │ *EmbeddingClient │
│   (SQLite:   │               │ (/v1/embeddings  │
│  documents + │               │  llama.cpp or    │
│   chunks)    │               │  compatible)     │
└──────────────┘               └──────────────────┘
```

## Components

You build each component and inject it — no globals, one `RAGServer` per
knowledge base:

| Type | Constructor | Purpose |
|------|-------------|---------|
| `*EmbeddingClient` | `NewEmbeddingClientWithTimeout(baseURL, model, apiKey, timeout)` | `/v1/embeddings` client (`NewEmptyEmbeddingClient()` + `Init()` for UI-configured setups; `apiKey` may be empty) |
| `*Store` | `NewStore(dbPath)` | SQLite storage, WAL mode, single connection (`NewEmptyStore()` + `Init()` for deferred configuration) |
| `*Chunker` | `NewChunker(chunkTokens, overlapTokens, minChunkTokens)` / `NewDefaultChunker()` | Section-aware splitting (sections = `\n\n` blocks) |
| `*CosineSimilarity` | `NewCosineSimilarity(topK, minP)` / `DefaultCosineSimilarity()` | Candidate search: topK (20) and minimum similarity (default 0.3); has an `Enabled` flag |
| `*MMRSelector` | `NewMMRSelector(topK, lambda)` / `DefaultMMRSelector()` | Diversity selection: topK (10), lambda (0.7, 1.0 = pure relevance); has an `Enabled` flag |
| `*RAGServer` | `NewRAGServer(embedder, store, chunker, cosine, mmr)` | Assembles everything — the public API below |

**Nil semantics in `NewRAGServer`:** `embedder` and `store` are mandatory.
A `nil` chunker becomes the default chunker, but a `nil` cosine or MMR
selector **disables that stage** (empty config, `Enabled: false`) — search
requires cosine, so pass `DefaultCosineSimilarity()` if in doubt.

## Document Indexing

```go
// From disk or URL — extraction is chosen by extension:
//   .htm/.html → HTML to text (block elements become sections)
//   .md        → Markdown text
//   otherwise  → plain text
err := ragSrv.AddDocument(ctx, "docs/guide.html", meta)

// From bytes you already have (uploads, WASM file dialogs):
err = ragSrv.AddDocumentFromContent(ctx, "notes.md", contentBytes, meta)
```

> **Note:** PDF and DOCX extraction are stubs — they currently index a
> placeholder string. Convert to HTML/Markdown/text first.

The document ID is a SHA-256 of source + extracted text, so re-adding
unchanged content simply replaces the existing entry (no duplicates); changed
content creates a *new* document, and the old one stays until you delete it.
Removal and inspection:

```go
_ = ragSrv.DeleteDocument(ctx, docID)
docs, _ := ragSrv.ListDocuments(ctx, []string{"wiki"})  // nil tags = all
tags, _ := ragSrv.ListTags(ctx)
chunks, documents, _ := ragSrv.Count(ctx)
```

### Tags and Metadata

Scoping is a document **metadata** property — a list of free-form tags,
stored as JSON alongside the document and inherited by every chunk. There is
no client-wide "current tag" scope:

```go
meta := &rag.DocMetadata{
	Tags:    []string{"project_alpha", "api"},
	Author:  "me", Date: "today", Version: "1.0",
}
```

`Search`, `ListDocuments`, and `Store.Search` take `tags []string` with
**OR logic**: a chunk matches when it carries *any* of the listed tags; pass
`nil` or an empty slice to search everything.

## Search Patterns

Three ways in, same pipeline behind them (embed query → cosine candidates →
MMR re-rank → optional token expansion → strip embeddings).

### 1. Manual

```go
results, err := ragSrv.Search(ctx, "how to configure", []string{"wiki"}, 4000)
```

A `maxTokens` budget > 0 expands each winning section outward (alternating
neighbour sections) up to its share of the budget and returns full `Document`
/`DocumentSection` reads via the helpers below. Search behaviour (topK, min
similarity, MMR) is component config — change it with `SetConfig`, not per
call.

```go
ragSrv.SetConfig(rag.RAGConfig{
	CosineEnable: true, CosineTopK: 40, CosineMinP: 0.25,
	MMREnable: true, MMRTopK: 8, MMRLambda: 0.5,
})
current := ragSrv.GetConfig()
```

### 2. Agent tools

Ready-made `orcollm.ToolHandler`s for the classic search → read → browse
trio:

```go
agent.AddTool("wiki_search",
	ragSrv.GetRAGToolHandler([]string{"wiki"}, 4000),
	"Search the wiki. Returns content if it fits, otherwise doc/section references.",
	ragSrv.GetRAGToolParameters())

agent.AddTool("wiki_get_document",
	ragSrv.GetDocumentToolHandler(),
	"Retrieve a full document or one section by doc_id (and section_id).",
	ragSrv.GetDocumentToolParameters())

agent.AddTool("wiki_explore",
	ragSrv.GetExploreKnowledgeHandler([]string{"wiki"}),
	"List the documents available in the knowledge base.",
	ragSrv.GetExploreKnowledgeParameters())
```

`wiki_search` adapts its response to the `maxTokens` budget: content that
fits is included inline; too-large content is replaced by `doc_id` /
`section_id` references plus a hint to fetch them with `wiki_get_document`.

### 3. Automatic context (workflow)

`RAGWorkflow` injects retrieved context into every user message *before* the
LLM sees it — no tools involved:

```go
wf := rag.NewAutoRAGContext(
	[]string{"wiki"}, // search tag scope
	4000,             // injected context token budget
	3,                // recent messages used to compose the search query
	"The knowledge base covers the internal wiki; prefer it for product questions.",
	conversation, ragSrv)
conversation.AddWorkflow(wf)
```

Each run: clone the conversation → ask the LLM for a search query from the
recent history → search (respecting `Tags`) → append formatted results to the
outgoing user message. Tweak `wf.Tags`, `wf.MaxTokens`,
`wf.SearchSystemMessage`, and `wf.ScoreSystemMessage` directly; the workflow
triggers whenever the last message is from the user. Works with any
`Raggable` — including a remote `raghttp.Connector`.

## Context Retrieval Helpers

```go
doc, _ := ragSrv.GetDocument(ctx, docID)                 // full text + sections
sec, _ := ragSrv.GetDocumentSection(ctx, docID, 2)       // one section
rng, _ := ragSrv.GetSectionsRange(ctx, docID, 1, 4)      // inclusive range, clamped
text, used, _ := ragSrv.ExpandToMaxTokens(ctx, docID, 5, 4000) // outward expansion
```

Standalone helpers: `rag.EstimateTokens(text)` (≈4 chars/token heuristic) and
`rag.ExtractFilename(source)`.

## Core Data Types

```go
type DocMetadata struct {         // stored as JSON, inherited by chunks
	Author, Date, Version string
	Tags                  []string
}

type DocumentTitle struct {       // ListDocuments entries
	ID       string
	Source   string
	Metadata *DocMetadata
}

type Document struct {            // DocumentTitle +
	Content  string
	Sections []string
}

type DocumentSection struct {     // DocumentTitle +
	Section    string
	SectionIdx int
}

type Chunk struct {
	ID, Content      string
	Embedding        []float32     // stripped from search results
	Metadata         *DocMetadata
	Source, DocID    string
	Index, SectionIndex int
}

type SearchResult struct {
	Chunk      *Chunk
	Similarity float32
	Rank       int                 // 1-based
}

type SearchResults struct {
	Query      string
	Results    []*SearchResult
	TotalFound int
}
```

## RAG as a Service

Expose the same `RAGServer` over JSON for browsers (WASM) or other processes
with [`raghttp`](raghttp/README.md), composed on the shared
[`orpc`](../../orpc/server.go) server. A runnable, flag-driven server lives in
[`raghttp/serve`](raghttp/serve/).

## Package Files

| File | Purpose |
|------|---------|
| `ragserver.go` | `RAGServer`: ingestion, search, expansion, tool handlers, config |
| `store.go` | SQLite CRUD + cosine search (WAL, single connection) |
| `chunk.go` | Section-aware chunking, token estimates, ID generation |
| `embeddingclient.go` | OpenAI-compatible `/v1/embeddings` client |
| `types.go` | Metadata, documents, chunks, search and config types |
| `raggable.go` | The `Raggable` interface (local server or remote connector) |
| `workflow.go` | `RAGWorkflow` automatic context injection |
| `extract/` | `ExtractHTML`, `ExtractHTMLURL`, `ExtractMarkdown`, `ExtractText`; PDF/DOCX stubs |

Manual test programs (not CI tests) live in [`tests/`](tests/) — they expect
a local embeddings server and your own fixtures under `testdata/`.
