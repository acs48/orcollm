// orcollm - Go LLM orchestration library for OpenAI-compatible APIs.
// Copyright (c) 2026 Carlo Seghi (https://github.com/acs48)
// SPDX-License-Identifier: MIT
// Project: https://github.com/acs48/orcollm
// Licensed under the MIT License; see the LICENSE file for details.

package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"time"

	"github.com/acs48/orcollm/orpc"
	"github.com/acs48/orcollm/rag"
	"github.com/acs48/orcollm/rag/raghttp"
)

func main() {
	// =================================================================-------
	// Start RAG HTTP server in background
	// =================================================================-------

	addr := flag.String("addr", "127.0.0.1:9095", "listen address (host:port)")
	embedURL := flag.String("embed-url", "http://127.0.0.1:8088", "embedding server base URL")
	embedModel := flag.String("embed-model", "nomic-embed-text", "embedding model name")
	embedKey := flag.String("embed-key", os.Getenv("ORCOLLM_API_KEY"), "embedding server API key")
	dbPath := flag.String("db", "rag_docs.db", "SQLite database file path")
	route := flag.String("route", "docs", "URL route prefix for the RAG API")
	flag.Parse()

	// Create RAG components
	embedder := rag.NewEmbeddingClientWithTimeout(*embedURL, *embedModel, *embedKey, 15*time.Minute)
	store, err := rag.NewStore(*dbPath)
	if err != nil {
		fmt.Println("Error creating store:", err)
		return
	}
	defer store.Close()

	chunker := rag.NewDefaultChunker()
	cosine := rag.DefaultCosineSimilarity()
	mmr := rag.DefaultMMRSelector()

	ragServer, err := rag.NewRAGServer(embedder, store, chunker, cosine, mmr)
	if err != nil {
		fmt.Println("Error creating RAG server:", err)
		return
	}

	// Wrap with HTTP server
	ragHTTP := raghttp.New(ragServer, 30*time.Second)

	// Create composite server and register RAG routes
	srv := orpc.New(*addr)
	ragHTTP.RegisterRoutes(srv.Mux(), *route)

	// Create a cancellable context for the server lifecycle
	srvCtx, srvCancel := context.WithCancel(context.Background())
	defer srvCancel()

	// Start server
	if err := srv.Start(srvCtx); err != nil {
		fmt.Println("Server error:", err)
	}
}
