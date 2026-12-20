# orcollm

A small Go library for orchestrating conversations with
OpenAI-compatible LLM servers — llama.cpp first — directly from your own code:
conversations, streaming, tool-calling agents, pluggable workflows, a RAG
extension, and a basic Fyne chat UI, in one module.

[![Go Reference](https://pkg.go.dev/badge/github.com/acs48/orcollm.svg)](https://pkg.go.dev/github.com/acs48/orcollm)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Table of Contents

- [Why orcollm?](#why-orcollm)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Conversations](#conversations)
- [Agents and Tools](#agents-and-tools)
- [Workflows](#workflows)
- [Events](#events)
- [Tuning Parameters](#tuning-parameters)
- [RAG: Retrieval-Augmented Generation](#rag-retrieval-augmented-generation)
- [HTTP Services: raghttp and orpc](#http-services-raghttp-and-orpc)
- [Chat UI](#chat-ui)
- [Examples and Manual Tests](#examples-and-manual-tests)
- [API Reference](#api-reference)
- [Built on Fyne](#built-on-fyne)
- [A personal project, as-is](#a-personal-project-as-is)
- [Author](#author)
- [License](#license)

---

## Why orcollm?

Let us be honest: there is no shortage of repositories doing this. Large
orchestration frameworks, thin API wrappers, agent toolkits — the space is
crowded, and most of them are better funded and better advertised than this.

orcollm exists for one author's pipeline, and the aim is deliberately narrow:

- **Simple** — a conversation is a struct, sending a message is one method,
  and streaming vs. non-streaming share the same call.
- **Controllable** — you know precisely what you are sending out of your computer
- **100% native Go, end to end** — including the agent tools: a tool is just
  a Go function (`func(ctx, args) (any, error)`) you register by name. No
  plugin subprocesses, no scripting layer, no schema ceremony beyond a plain
  property map.
- **A RAG extension already provided** — the `rag` subpackage ships chunking,
  embeddings, SQLite storage, cosine + MMR search, and ready-made agent-tool
  and workflow integrations; no separate database server.
- **Runs directly from your code** — it is a library, not a service. Import
  it and the LLM pipeline lives inside your process. (Optional `orpc`/`raghttp`
  helpers exist for the cases where you do want an HTTP or WASM client.)
- **A basic UI out of the box** — a Fyne-based chat widget and a
  multi-provider agent UI shell come with the module, native and WASM.
- **Most importantly: it fits my own pipeline.** Every feature here grew from
  personal projects that needed it — nothing was built to a roadmap, and the
  API reflects what worked for one user.

If that matches what you need, use it. If not, the field is full of
alternatives — no hard feelings.

---

## Installation

```bash
go get github.com/acs48/orcollm
```

Then import it in your Go code:

```go
import "github.com/acs48/orcollm"
```

### Requirements

- Go 1.25 or later
- An OpenAI-compatible server to point it at — llama.cpp
  (`llama-server`), vLLM, or a hosted API. llama.cpp-specific generation
  parameters are sent as extra JSON fields and ignored by other servers.
- The `rag` subpackage uses [SQLite](https://github.com/mattn/go-sqlite3),
  which requires CGO (a C compiler) to build.
- The `ui` subpackage is built on [Fyne v2](https://fyne.io/) (see
  [Built on Fyne](#built-on-fyne)).

---

## Quick Start

```go
package main

import (
	"fmt"

	"github.com/acs48/orcollm"
)

func main() {
	client := orcollm.NewClient("http://127.0.0.1:8000", "your-api-key")

	conversation := orcollm.NewConversation("my-model", client)
	_ = conversation.SetSystemMessage("You are a helpful assistant.")
	conversation.SetTemperature(0.7)

	// Streaming: the callback sees every chunk; the return value carries
	// the accumulated final response.
	_, err := conversation.SendUserMessage("Hello!", orcollm.NewFmtStream(), nil)
	if err != nil {
		fmt.Println("Error:", err)
		return
	}
	fmt.Println()
}
```

`NewFmtStream()` is a ready-made callback that prints deltas, reasoning
sections, and tool-call markers to stdout; `NewWriterStream(w)` does the same
to any `io.Writer`. Pass `nil` as the callback for a non-streaming call and
read `resp.Choices[0].Message.Content` from the returned `*Response`.

The examples are configuration-driven: `ORCOLLM_BASE_URL`, `ORCOLLM_API_KEY`
and `ORCOLLM_MODEL` override the defaults (see
[baseExample](baseExample/)).

---

## Conversations

`Conversation` is the core type: it owns the message history, talks to the
server, tracks token usage, and runs your workflows.

```go
resp, err := conversation.SendUserMessage("Tell me a joke", streamer, ctx)

history := conversation.GetMessages()      // deep-safe copy of the history
conversation.DeleteLastMessage()           // undo
conversation.DeleteReasoning()             // drop reasoning text, save tokens
clone := conversation.Clone(false, true)   // branch: fresh history, same tools
```

- **One method, two modes** — same call with or without a stream callback;
  streaming responses are accumulated for you (content, reasoning, and
  fragmented tool calls merged across chunks).
- **Context everywhere** — every send takes a `context.Context` (`nil` is
  allowed) that cancels the HTTP request and any tool/workflow work.
- **Multimodal input** — `SendMultiUserMessage(callback, ctx, items...)`
  takes `ContentItem`s: text plus `image_url` entries (URL or base64 data).
- **Reasoning support** — reasoning/thought deltas from Qwen-style and
  DeepSeek-style models land in `AssistantMessage.Reasoning` while content
  streams normally, so UIs can show or hide the thinking.
- **Usage and timings** — `resp.Usage` totals feed `conversation.TotalTokens`;
  llama.cpp per-token `Timings` are surfaced too.
- **Retry / timeout / cancellation** — `SetRequestTimeout`, `SetRequestRetries`
  (exponential backoff), `SetWorkflowTimeout`, `SetToolsTimeout`.

`SystemMessage`, `UserMessage`, `AssistantMessage`, and `ToolMessage` all
implement the `MessageI` interface (`GetRole`, `GetContent`, `GetToolCalls`,
`AppendText`, `DeepCopy`, ...) if you prefer to build histories yourself.

---

## Agents and Tools

A tool is an ordinary Go function. Register it on a conversation or agent:

```go
agent := orcollm.NewAgent("my-model", client)
_ = agent.SetSystemMessage("You are a helpful assistant with tools.")

agent.AddTool(
	"get_weather",
	func(ctx context.Context, args map[string]any) (any, error) {
		city, _ := args["location"].(string)
		return map[string]any{"city": city, "temperature": "22C"}, nil
	},
	"Get the weather for a location",
	map[string]any{
		"location": map[string]any{"type": "string", "description": "City", "required": true},
	},
)

agent.SetMaxIterations(10) // tool-call rounds before giving up
resp, err := agent.SendUserMessage("What is the weather in Paris?", streamer, nil)

fmt.Println(resp.Choices[0].Message.Content)
fmt.Printf("tool calls: %d, iterations: %d\n", resp.ToolCallsMade, resp.Iterations)
```

- **`Agent` is a `Conversation` that drives itself** — it executes requested
  tool calls, sends the results back, and keeps looping until the model gives
  a final answer. `AgentResponse` adds `ToolCallsMade`, `Iterations`, and any
  `ExecutionErrors`.
- **A `ToolHandler` receives the caller's `context.Context`** — long tools
  participate in cancellation and deadlines for free.
- **Non-string results are JSON-marshalled** automatically into the tool
  message the model reads back.
- **Tools can be toggled at runtime** — `SetToolEnabled("get_weather", false)`
  hides a tool from the model without unregistering it; `SetToolChoice` /
  `RequireTool` force behavior.
- **Manual mode still available** — on a plain `Conversation` you execute
  `resp.Choices[0].Message.ToolCalls` yourself via the embedded registry
  (`ExecuteToolCall(ctx, tc)`) and reply with `SendToolMessage(results, cb, ctx)`.

---

## Workflows

A workflow is a small trigger + action attached to a conversation. Triggers
are checked — and triggered workflows executed — **before and after every
LLM call**, on both `Conversation` and `Agent`.

| Workflow | Trigger | Effect |
|---|---|---|
| `CompactHistory` | tokens ≥ threshold × context window | summarizes old history into one message via a cloned sub-conversation |
| `TokenCounter` | one-shot at a token count | fires your callback when the conversation crosses a threshold |
| `ConversationSnapshot` | every round | keeps a ring buffer of full histories; `RevertToLast(cb, ctx)` undoes conversation state |
| `TimestampInjector` | every user message | prepends an `[AUTOGENERATED: today is ... ]` timestamp so the model knows "now" |
| `rag.RAGWorkflow` | every user message | retrieves from a RAG store and injects context automatically |

```go
conversation.AddWorkflow(orcollm.NewTimestampInjector(conversation))
conversation.AddWorkflow(orcollm.NewCompactHistory(conversation, 0.8, nil))

snap := orcollm.NewConversationSnapshot(conversation, 12)
conversation.AddWorkflow(snap)

// later, undo the last round:
if _, removed, err := snap.RevertToLast(nil, nil); err == nil {
	fmt.Println("removed", removed, "messages")
}
```

Custom workflows implement three methods — this is also how the RAG workflow
and the UI's rename workflow plug in:

```go
type Workflowable interface {
	CheckTrigger() bool                             // should I run now?
	Workflow(cb orcollm.StreamCallback, ctx context.Context) error
	String() string                                 // name for logs/events
}
```

Anything embedding `WorkflowBase` gets the same engine — `AddWorkflow`,
`RemoveWorkflow`, `WorkflowCount`, execution history, per-workflow timeouts,
and workflow-context events in the event stream.

**Coming shortly:** triggers and schedules. The same engine will extend beyond
the before/after-LLM-round cycle — workflows fired by external trigger events
from your application, and workflows fired by time-based schedules.

---

## Events

Conversations emit a synchronous event for every message, workflow start/end,
timing update, and error — this is how the bundled UI renders streaming chat
without polling internals:

```go
conversation.Logger.OnEvent = func(ev orcollm.EventContext, data any, history orcollm.MessageHistory) {
	switch ev.EventType {
	case orcollm.EventTypeUserMessage, orcollm.EventTypeAssistantMessage:
		// update a UI, write an audit log, feed a metrics pipeline...
	}
}
```

The callback receives an immutable deep copy of the history plus the message
that fired the event; `EventContext.IsWorkflowContext` distinguishes main-loop
traffic from workflow sub-conversation traffic.

---

## Tuning Parameters

All sampling/penalty/control parameters are ordinary setters, and every one
can be handed back to the server: values are pointers internally, so
`SetTemperature(0.2)` sends the field and `UnsetTemperature()` omits it,
letting the server apply its own default.

| Set / Unset | Purpose |
|---|---|
| `Temperature` | randomness |
| `TopP`, `TopK`, `MinP` | candidate selection strategies |
| `PresencePenalty`, `FrequencyPenalty` | additive repetition penalties (OpenAI-style) |
| `RepetitionPenalty` | multiplicative penalty (llama.cpp `repeat_penalty`) |
| `MaxTokens`, `Stop`, `Seed` | output length, stop sequences, reproducibility |
| `ReasoningEffort` | `low`/`medium`/`high` (OpenAI reasoning models) |

llama.cpp extras, sent through when the server understands them:
`TopNSigma`, `TypicalP`, `RepeatLastN`, `IgnoreEOS`, `NKeep`, `NDiscard`,
`Grammar` (BNF-constrained output), `Mirostat`, `ReturnProgress`,
`TimingsPerToken`, `ReasoningFormat`, `BackendSampling`.

A few starting points that work well with local models:

| Goal | Suggested |
|---|---|
| Factual / code | `Temperature 0.1–0.3`, `TopP 0.9`, `MinP 0.05` |
| General chat | `Temperature 0.7`, `TopP 0.9`, `RepetitionPenalty 1.1` |
| Creative | `Temperature 0.9–1.1`, `TopP 0.95`, `PresencePenalty 0.1` |

The reasoning behind each parameter is documented on the setters themselves.

---

## RAG: Retrieval-Augmented Generation

The `rag` subpackage is a complete, dependency-light retrieval stack: extract
(HTML / Markdown / text) → chunk with overlap → embed through any
OpenAI-compatible embeddings server → store in SQLite → search by cosine
similarity with optional MMR re-ranking and token-budget expansion.

```go
import "github.com/acs48/orcollm/rag"

ctx := context.Background()

embedder := rag.NewEmbeddingClientWithTimeout("http://127.0.0.1:8088", "nomic-embed-text", "", 15*time.Minute)
store, err := rag.NewStore("wiki.db") // SQLite, WAL mode
defer store.Close()

ragSrv, err := rag.NewRAGServer(embedder, store, rag.NewDefaultChunker(),
	rag.DefaultCosineSimilarity(), rag.DefaultMMRSelector())

err = ragSrv.AddDocument(ctx, "docs/architecture.md", &rag.DocMetadata{
	Tags: []string{"wiki"}, Author: "me", Date: "today", Version: "1.0",
})

results, err := ragSrv.Search(ctx, "how does the ingestion pipeline work?", []string{"wiki"}, 4000)
for _, r := range results.Results {
	fmt.Printf("%.2f  %s...\n", r.Similarity, r.Chunk.Content)
}
```

Feeding it to an agent is a one-liner — `RAGServer` exports ready-made
`orcollm.ToolHandler`s:

```go
agent.AddTool("wiki_search",
	ragSrv.GetRAGToolHandler([]string{"wiki"}, 4000),
	"Search the wiki knowledge base",
	ragSrv.GetRAGToolParameters())
```

...or skip tools entirely and let the conversation retrieve on its own:

```go
conversation.AddWorkflow(rag.NewAutoRAGContext([]string{"wiki"}, 4000, 3, "", conversation, ragSrv))
```

`RAGWorkflow` generates a search query from the recent history with a cloned
sub-conversation, retrieves, and injects the material into the outgoing user
message — the model never has to think about calling a search tool.

---

## HTTP Services: raghttp and orpc

For browser/WASM clients or process separation, `rag/raghttp` exposes the
same `RAGServer` as JSON routes, and `orpc` is a tiny composite HTTP server
(shared `ServeMux`, static file serving, health endpoint, CORS, graceful
shutdown) meant for hosting several services on one port:

```go
httpSrv := raghttp.New(ragSrv, 30*time.Second)

srv := orpc.New("127.0.0.1:9095")
httpSrv.RegisterRoutes(srv.Mux(), "wiki")  // /api/rag/wiki/...
srv.HandleStatic("/ui", "./wasm")
srv.Start(ctx)
```

On the client side, `raghttp.Connector` implements both the RAG calls and the
`rag.Raggable` interface over plain HTTP — so tools, workflows, and WASM
frontends talk to a remote RAG server exactly as they do to a local one:

```go
conn := raghttp.NewConnector("http://127.0.0.1:9095", "wiki")
results, err := conn.Search(ctx, "query", nil, 2000)
```

`raghttp/serve` is a runnable, flag-driven server example; the REST routes
are documented in [rag/raghttp/README.md](rag/raghttp/README.md).

---

## Chat UI

The `ui` subpackage (package `orcollmui`) ships the chat frontend used by the
demo app: a streaming `ChatWidget` on top of the event system, and
`OrcoLLMUi` — a complete multi-provider / multi-agent / multi-session shell
with provider and agent management, RAG attachment, and session rename
workflows.

```go
import orcollmui "github.com/acs48/orcollm/ui"

app := app.New()
win := app.NewWindow("orcollm")

chat := orcollmui.NewChatWidget(agent, win) // one agent, one chat pane
win.SetContent(chat)
win.ShowAndRun()
```

For the full shell, see [`ui/example`](ui/example/) — it wires `OrcoLLMUi`
with a default provider and agent, adds the dashboard-tools agent hooks, and
runs unchanged as a native app or in the browser via WASM
(`fyne serve` inside the example folder).

The dashboard tool handlers in `ui/dashboard` let an agent render KPI cards,
gauges, charts, and sparklines as part of the chat stream — the example shows
the full registration pattern.

---

## Examples and Manual Tests

| What | How |
|---|---|
| Basic conversation (CLI) | `go run ./baseExample` (`ORCOLLM_BASE_URL`, `ORCOLLM_API_KEY`, `ORCOLLM_MODEL`) |
| Chat UI demo (native) | `go run ./ui/example` (`ORCOLLM_BASE_URL`, `ORCOLLM_API_KEY`) |
| Chat UI demo (browser) | `fyne serve` inside `ui/example/` |
| RAG HTTP server | `go run ./rag/raghttp/serve --help` for `-addr -embed-url -embed-model -embed-key -db -route` |
| RAG manual tests | `cd rag/tests; go run .` and `cd rag/raghttp/tests; go run .` — need a local embeddings server and your own `testdata/` fixtures |

Everything binds to `127.0.0.1` by default; point it at your own model and
embedding servers instead of editing code.

---

## API Reference

For the complete, always-current documentation see
[pkg.go.dev/github.com/acs48/orcollm](https://pkg.go.dev/github.com/acs48/orcollm).
Every exported type and setter carries its own doc comment; the package
overview lists the same topics as this page.

---

## Built on Fyne

Only the `ui` subpackage touches [Fyne](https://fyne.io) — the core library,
`rag`, `raghttp`, and `orpc` are plain Go with no UI dependency. The UI layer
uses Fyne through its public API, and the example additionally builds on
[wesktop](https://github.com/acs48/wesktop), the author's Fyne toolkit layer.
Fyne belongs to its developers (BSD-3-Clause); this project is not affiliated with or
endorsed by the Fyne project.

---

## A personal project, as-is

orcollm is a personal library, written to fit **my own pipeline** and
published in case it fits someone else's. It comes **without warranty and
without any promise of future maintenance**: no roadmap beyond the features my
own pipeline needs next, no release cadence, no support obligation. Changes
happen when my projects need them; issues and pull requests are read, nothing
more.

It is MIT-licensed, so if the repository ever goes quiet it remains yours to
keep, fork, and maintain. The MIT "AS IS" clause is the entire deal here.

---

## Author

Carlo Seghi ([@acs48](https://github.com/acs48)).

## License

This project is licensed under the MIT License — see the
[LICENSE](LICENSE) file for details.

### Third-Party Notices

orcollm vendors no third-party source and derives no code from other
projects; everything it uses lives in `go.mod` as separate, unmodified Go
modules under their own licenses — no NOTICE file obligations are triggered:

- [Fyne v2](https://fyne.io) — BSD-3-Clause (UI layer only; see
  [Built on Fyne](#built-on-fyne))
- `github.com/mattn/go-sqlite3` — MIT (embeds the public-domain SQLite engine)
- `golang.org/x/net` — BSD-3-Clause (HTML parsing in `rag/extract`)
- `github.com/go-gl/glfw` — BSD-3-Clause (graphics binding pulled in by Fyne)
- `github.com/acs48/wesktop` and `github.com/acs48/logutil` — MIT (the
  author's own libraries, used by `ui` and throughout the codebase)

All remaining transitive dependencies are likewise permissively licensed
(MIT / BSD-style); the authoritative list is `go.mod` and `go.sum`.
