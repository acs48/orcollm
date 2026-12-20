# raghttp

HTTP/JSON wrapper for the [`rag`](../README.md) package: a native Go process
hosts the `RAGServer` (SQLite + embeddings), and remote clients —
especially **WASM/browser** apps that have no filesystem or database access —
talk to it through a plain REST API using `Connector`.

| Role | Type | Notes |
|------|------|-------|
| Server side | `raghttp.New(ragSrv, timeout)` → `*RAGServerHTTP` | Registers JSON routes on any `http.ServeMux` |
| Client side | `raghttp.NewConnector(baseURL, dbName)` → `*Connector` | Implements `rag.Raggable` — works as a drop-in for tools and workflows |

## Server Side

`RAGServerHTTP` does not own a listener; you mount its routes and host them
yourself. The natural host is [`orpc`](../../orpc/server.go), which adds
health, static files, CORS, and graceful shutdown:

```go
httpSrv := raghttp.New(ragSrv, 30*time.Second)

srv := orpc.New("127.0.0.1:9095")
httpSrv.RegisterRoutes(srv.Mux(), "wiki") // under /api/rag/wiki/
srv.HandleStatic("/ui", "./wasm")         // the WASM client, same port
srv.Start(ctx)
```

`RegisterRoutes(mux, dbName)` scopes all endpoints under
`/api/rag/<dbName>/` — pass several `RAGServer`s with different names to
serve multiple knowledge bases from one process, or pass `""` for the plain
`/api/rag/` prefix. The `timeout` bounds every request handler's context
(`0` = no added timeout; caller cancellation always propagates).

A complete runnable server with `-addr -embed-url -embed-model -embed-key
-db -route` flags is in [`serve/`](serve/).

## Client Side (native or WASM)

```go
conn := raghttp.NewConnector("http://127.0.0.1:9095", "wiki")

if err := conn.HealthCheck(ctx); err != nil { /* server unreachable */ }

results, err := conn.Search(ctx, "quarterly revenue", []string{"finance"}, 4096)
docs, err := conn.ListDocuments(ctx, []string{"finance"})
doc, err := conn.GetDocument(ctx, docID)            // full document
sec, err := conn.GetDocumentSection(ctx, docID, 2)  // single section
chunks, documents, err := conn.Count(ctx)
tags, err := conn.ListTags(ctx)
err = conn.DeleteDocument(ctx, docID)

// Indexing: the client reads content and uploads it base64-encoded —
// the server never touches the client's filesystem.
err = conn.AddDocument(ctx, "reports/2024.pdf", &rag.DocMetadata{
	Tags: []string{"finance", "2024"},
})
// For WASM, where a file dialog already produced the bytes:
err = conn.AddDocumentFromContent(ctx, "notes.md", fileBytes, meta)

// Runtime search-config (partial updates, nil fields omitted):
cfg, err := conn.GetConfig(ctx)
err = conn.SetConfig(ctx, map[string]any{"cosine_top_k": 40, "mmr_enabled": false})
```

Because `Connector` implements `rag.Raggable`, remote knowledge bases plug
into exactly the same code as local ones:

```go
agent.AddTool("wiki_search",
	conn.GetRAGToolHandler([]string{"wiki"}, 4000),
	"Search the remote wiki",
	conn.GetRAGToolParameters())

conversation.AddWorkflow(rag.NewAutoRAGContext([]string{"wiki"}, 4000, 3, "", conversation, conn))
```

`AddDocument` reads a local path itself (fetching `http(s)` URLs through the
HTML extractor); `AddDocumentFromContent` skips reading entirely — that is
the WASM file-dialog path, where a picker already produced the bytes.

## REST API

All paths are prefixed `/api/rag/` (or `/api/rag/<dbName>/`). JSON in, JSON
out; errors come back as `{"error": "..."}` with a 4xx/5xx status.

| Method | Endpoint | Purpose |
|--------|----------|---------|
| POST | `search` | `{"query", "tags"?, "max_tokens"?}` → `SearchResults` |
| POST | `add_document` | `{"source", "data" (base64, required), "metadata"?}` → `{"ok", "source"}` |
| POST | `get_document` | `{"doc_id", "section_id"?}` → full `Document` or one `DocumentSection` |
| POST | `explore` | `{"tags"?}` (OR logic) → array of `DocumentTitle` |
| POST | `delete` | `{"doc_id"}` → `{"ok", "doc_id"}` |
| GET | `count` | → `{"chunks", "documents"}` |
| GET | `tags` | → `{"count", "tags"}` |
| GET/POST | `config` | get current / apply partial `RAGConfig` updates |
| GET | `health` | → `{"status": "ok"}` |

### search

```json
// POST /api/rag/wiki/search
{"query": "quarterly revenue", "tags": ["finance"], "max_tokens": 4096}

// Response — rag.SearchResults; embeddings are stripped
{
  "query": "quarterly revenue",
  "results": [
    {
      "chunk": {
        "id": "…", "content": "…", "source": "report.pdf",
        "document_id": "abc123", "chunk_index": 3, "section_index": 1,
        "metadata": {"tags": ["finance"]}
      },
      "similarity": 0.81,
      "rank": 1
    }
  ],
  "num_results": 12
}
```

### add_document

```json
// POST /api/rag/wiki/add_document
{
  "source": "report.pdf",
  "data": "<base64 of the raw file bytes>",
  "metadata": {"tags": ["finance", "2024"], "author": "me"}
}

// Response
{"ok": true, "source": "report.pdf"}
```

The server stores the document under the *base name* of `source` — full
client-side paths never enter the database.

### get_document / explore

```json
// POST /api/rag/wiki/get_document  (omit section_id for the whole document)
{"doc_id": "abc123"}
{"doc_id": "abc123", "source": "report.pdf", "metadata": {"tags": ["finance"]},
 "full_content": "…", "sections": ["…", "…"]}

{"doc_id": "abc123", "section_id": 0}
{"doc_id": "abc123", "source": "report.pdf", "metadata": {"tags": ["finance"]},
 "section": "…", "section_index": 0}

// POST /api/rag/wiki/explore
{"tags": ["finance"]}
[{"doc_id": "abc123", "source": "report.pdf", "metadata": {"tags": ["finance"]}}]
```

### config

```json
// GET /api/rag/wiki/config — full current configuration
{"cosine_enabled": true, "cosine_top_k": 20, "cosine_min_p": 0.3,
 "mmr_enabled": true, "mmr_top_k": 10, "mmr_lambda": 0.7}

// POST — partial update: only the fields you send are changed
{"cosine_top_k": 40, "mmr_enabled": false}
```

## CORS and Deployment Notes

Browser clients need CORS: `orpc` enables `Access-Control-Allow-Origin: *`
through its middleware by default (`SetCORS(false)` to opt out, host your own
middleware otherwise). The endpoints have **no authentication** — run on
loopback or a trusted network, or put an authenticating proxy in front.

## Manual Test

[`tests/ragserver_adddocument.go`](tests/ragserver_adddocument.go) starts the
server in-process and exercises every endpoint through `Connector` (health,
count, add with duplicate check, list, get, search, delete). Run it from its
own directory with a local embeddings server up and your fixtures in
`testdata/`:

```bash
cd rag/raghttp/tests
go run .
```
