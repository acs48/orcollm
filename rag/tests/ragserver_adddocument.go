// orcollm - Go LLM orchestration library for OpenAI-compatible APIs.
// Copyright (c) 2026 Carlo Seghi (https://github.com/acs48)
// SPDX-License-Identifier: MIT
// Project: https://github.com/acs48/orcollm
// Licensed under the MIT License; see the LICENSE file for details.

package main

import (
	"context"
	"fmt"
	"time"

	"github.com/acs48/orcollm/rag"
)

// Manual test program for the rag package. It expects a reachable local
// embedding server and fixtures under ./testdata. Run it from this directory:
//
//	cd rag/tests && go run .
const (
	embeddingURL   = "http://127.0.0.1:8088"
	embeddingModel = "nomic-embed-text"
	dbPath         = "testdata/wiki.db"
	docHTMLPath    = "testdata/doc1.htm"
	docMDPath      = "testdata/doc2.md"
)

func main() {
	fmt.Println("=== Basic RAG Example ===")
	fmt.Println()

	embedder := rag.NewEmbeddingClientWithTimeout(embeddingURL, embeddingModel, "", 15*time.Minute)

	store, err := rag.NewStore(dbPath)
	if err != nil {
		fmt.Printf("Error creating store: %v\n", err)
		return
	}

	client, err := rag.NewRAGServer(embedder, store, rag.NewDefaultChunker(), rag.DefaultCosineSimilarity(), rag.DefaultMMRSelector())
	if err != nil {
		fmt.Printf("Error creating RAG client: %v\n", err)
		return
	}
	defer store.Close()

	fmt.Println("=== Simple LLM API Demo ===")
	fmt.Println()

	chunks, docs, err := client.Count(context.Background())
	if err == nil {
		fmt.Println(chunks, docs)
	} else {
		fmt.Println(err)
	}

	if err := client.AddDocument(
		context.Background(),
		docHTMLPath, &rag.DocMetadata{
			Tags:    []string{"finance"},
			Author:  "Me",
			Date:    "Today",
			Version: "1.0.0",
		}); err != nil {
		fmt.Printf("Error adding HTML document: %v\n", err)
	} else {
		fmt.Println("  Indexed: doc1.htm")
	}

	if err := client.AddDocument(
		context.Background(),
		docMDPath, &rag.DocMetadata{
			Tags:    []string{"api_call", "golang"},
			Author:  "Me",
			Date:    "Today",
			Version: "1.0.0",
		}); err != nil {
		fmt.Printf("Error adding md document: %v\n", err)
	} else {
		fmt.Println("  Indexed: doc2.md")
	}

	chunks, docs, err = client.Count(context.Background())
	if err == nil {
		fmt.Println(chunks, docs)
	} else {
		fmt.Println(err)
	}

	// add another time and verify we have no duplicates
	if err := client.AddDocument(
		context.Background(),
		docHTMLPath, &rag.DocMetadata{
			Tags:    []string{"finance"},
			Author:  "Me",
			Date:    "Today",
			Version: "1.0.0",
		}); err != nil {
		fmt.Printf("Error adding HTML document: %v\n", err)
	} else {
		fmt.Println("  Indexed: doc1.htm")
	}

	tags, err := client.ListTags(context.Background())
	if err == nil {
		fmt.Println(tags)
	} else {
		fmt.Println(err)
	}

	docList, err := client.ListDocuments(context.Background(), nil)
	if err == nil {
		fmt.Println(docList)
	} else {
		fmt.Println(err)
	}

	chunks, docs, err = client.Count(context.Background())
	if err == nil {
		fmt.Println(chunks, docs)
	} else {
		fmt.Println(err)
	}

	doc, err := client.GetDocument(context.Background(), docList[0].ID)
	if err == nil {
		fmt.Println(doc)
	} else {
		fmt.Println(err)
	}

	sec, err := client.GetDocumentSection(context.Background(), docList[1].ID, 2)
	if err == nil {
		fmt.Println(sec)
	} else {
		fmt.Println(err)
	}

	search, err := client.SearchAsTool(context.Background(), "explore RAG database", []string{"api_call"}, 4000)
	if err == nil {
		fmt.Println(search)
	} else {
		fmt.Println(err)
	}

	search2, err := client.Search(context.Background(), "add document", []string{}, 4000)
	if err == nil {
		fmt.Println(search2)
	} else {
		fmt.Println(err)
	}

	for i := range docList {
		docid := docList[i].ID

		err = client.DeleteDocument(context.Background(), docid)
		if err != nil {
			fmt.Println(err)
		}
	}

	chunks, docs, err = client.Count(context.Background())
	if err == nil {
		fmt.Println(chunks, docs)
	} else {
		fmt.Println(err)
	}

}
