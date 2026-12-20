// orcollm - Go LLM orchestration library for OpenAI-compatible APIs.
// Copyright (c) 2026 Carlo Seghi (https://github.com/acs48)
// SPDX-License-Identifier: MIT
// Project: https://github.com/acs48/orcollm
// Licensed under the MIT License; see the LICENSE file for details.

// Package raghttp provides a REST client (Connector) that communicates with
// a raghttp server. It is designed to be used from WASM (js/wasm) builds
// where direct SQLite access is not available.
//
// Usage (WASM side):
//
//	ragSrv := raghttp.NewConnector("http://localhost:9095")
//	results, err := ragSrv.Search(ctx, "my query", []string{"finance"}, 4096)
//
// Usage (server side):
//
//	ragSrv := rag.NewRAGServer(...)
//	httpSrv := raghttp.New(ragSrv)
//	httpSrv.Start(ctx, "localhost:9095")
package raghttp

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/acs48/orcollm/rag"
	"github.com/acs48/orcollm/rag/extract"
)

// Connector is an HTTP client that talks to a raghttp server.
// It is safe to use from WASM (js/wasm) builds.
type Connector struct {
	baseURL string // e.g. "http://localhost:9095"
	client  *http.Client
}

// NewConnector creates a new connector pointing at the given base URL.
// The base URL should not include a trailing slash.
// The default HTTP client has no timeout (relies on request-level context).
func NewConnector(baseURL string, dbName string) *Connector {
	prefix := baseURL + "/api/rag"
	if dbName != "" {
		prefix += "/" + dbName
	}
	return &Connector{
		baseURL: prefix,
		client:  &http.Client{Timeout: 5 * time.Minute},
	}
}

// SetClient allows replacing the default HTTP client (useful for timeouts).
func (c *Connector) SetClient(client *http.Client) {
	c.client = client
}

// ---- Public Methods ----

// Search performs a RAG search and returns the formatted result map.
// Tags uses OR logic: chunks matching any of the provided tags are returned.
// The returned map has the same structure as rag.RAGServer.FormatResults output:
//
//	{
//	  "query": "...",
//	  "count": 5,
//	  "total": 20,
//	  "results": [...],
//	  "hint": "content included..."
//	}
func (c *Connector) Search(ctx context.Context, query string, tags []string, maxTokens int) (*rag.SearchResults, error) {
	reqBody := map[string]interface{}{
		"query":      query,
		"tags":       tags,
		"max_tokens": maxTokens,
	}

	retV := &rag.SearchResults{}
	err := c.postJSON2(ctx, "/search", reqBody, retV)
	if err != nil {
		return nil, fmt.Errorf("rag search failed: %w", err)
	}
	return retV, nil
}

func (c *Connector) SearchAsTool(ctx context.Context, query string, tags []string, maxTokens int) (map[string]any, error) {
	r, e := c.Search(ctx, query, tags, maxTokens)
	if e != nil {
		return nil, fmt.Errorf("search failed: %w", e)
	}

	return rag.FormatResults(r, maxTokens), nil
}

// AddDocument adds a document to the RAG index on the server.
// The client reads the file itself (matching RAGServer.AddDocument behavior),
// then sends as base64 to the server. For URLs, the client fetches and extracts.
// For WASM builds where the file is already read by the UI (e.g., Fyne file dialog),
// use AddDocumentFromContent instead.
func (c *Connector) AddDocument(ctx context.Context, source string, metadata *rag.DocMetadata) error {
	var content []byte
	var err error

	if strings.HasPrefix(source, "http://") || strings.HasPrefix(source, "https://") {
		content = extract.ExtractHTMLURL(source)
	} else {
		content, err = os.ReadFile(source)
		if err != nil {
			return fmt.Errorf("failed to read file: %w", err)
		}
	}

	reqBody := map[string]interface{}{
		"source":   source,
		"data":     base64.StdEncoding.EncodeToString(content),
		"metadata": metadata,
	}

	_, err = c.postJSON(ctx, "/add_document", reqBody)
	if err != nil {
		return fmt.Errorf("rag add_document failed: %w", err)
	}
	return nil
}

// AddDocumentFromContent adds a document to the RAG index using pre-read content.
// This is useful for WASM builds where the file was already read by the browser's
// file dialog (Fyne URIReadCloser) and the server cannot access the local filesystem.
// The source parameter is used as the document identifier (typically the filename).
func (c *Connector) AddDocumentFromContent(ctx context.Context, source string, data []byte, metadata *rag.DocMetadata) error {
	reqBody := map[string]interface{}{
		"source":   source,
		"data":     base64.StdEncoding.EncodeToString(data),
		"metadata": metadata,
	}

	_, err := c.postJSON(ctx, "/add_document", reqBody)
	if err != nil {
		return fmt.Errorf("rag add_document_from_content failed: %w", err)
	}
	return nil
}

// GetDocument retrieves a full document or a specific section by doc_id.
// Pass sectionID < 0 to retrieve the full document.
func (c *Connector) GetDocument(ctx context.Context, docID string) (*rag.Document, error) {
	reqBody := map[string]interface{}{
		"doc_id": docID,
	}

	retV := &rag.Document{}
	err := c.postJSON2(ctx, "/get_document", reqBody, retV)
	if err != nil {
		return nil, fmt.Errorf("rag get_document failed: %w", err)
	}
	return retV, nil
}

func (c *Connector) GetDocumentSection(ctx context.Context, docID string, sectionID int) (*rag.DocumentSection, error) {
	reqBody := map[string]interface{}{
		"doc_id": docID,
	}
	if sectionID >= 0 {
		reqBody["section_id"] = sectionID
	}

	retV := &rag.DocumentSection{}
	err := c.postJSON2(ctx, "/get_document", reqBody, retV)
	if err != nil {
		return nil, fmt.Errorf("rag get_document failed: %w", err)
	}
	return retV, nil
}

// ListDocuments lists documents matching any of the given tags (OR logic).
// Pass an empty slice to return all documents (same as Explore).
// Returns: {"count": N, "documents": [{"id":..., "source":..., "tags":...}, ...]}
func (c *Connector) ListDocuments(ctx context.Context, tags []string) ([]rag.DocumentTitle, error) {
	reqBody := map[string]interface{}{
		"tags": tags,
	}

	var titles []rag.DocumentTitle
	err := c.postJSON2(ctx, "/explore", reqBody, &titles)
	if err != nil {
		return nil, fmt.Errorf("rag explore by tags failed: %w", err)
	}

	return titles, nil
}

// DeleteDocument removes a document and its chunks from the RAG index.
func (c *Connector) DeleteDocument(ctx context.Context, docID string) error {
	reqBody := map[string]interface{}{
		"doc_id": docID,
	}

	_, err := c.postJSON(ctx, "/delete", reqBody)
	if err != nil {
		return fmt.Errorf("rag delete failed: %w", err)
	}
	return nil
}

// Count returns the number of chunks and documents in the RAG index.
func (c *Connector) Count(ctx context.Context) (chunks int, documents int, err error) {
	result, err := c.getJSON(ctx, "/count")
	if err != nil {
		return 0, 0, fmt.Errorf("rag count failed: %w", err)
	}

	chunksF, _ := result["chunks"].(float64)
	documentsF, _ := result["documents"].(float64)
	return int(chunksF), int(documentsF), nil
}

// HealthCheck returns nil if the server is reachable and healthy.
func (c *Connector) HealthCheck(ctx context.Context) error {
	_, err := c.getJSON(ctx, "/health")
	if err != nil {
		return fmt.Errorf("rag health check failed: %w", err)
	}
	return nil
}

// ListTags returns all unique tags from document metadata in the RAG index.
func (c *Connector) ListTags(ctx context.Context) ([]string, error) {
	result, err := c.getJSON(ctx, "/tags")
	if err != nil {
		return nil, fmt.Errorf("rag list tags failed: %w", err)
	}

	tagsRaw, ok := result["tags"].([]interface{})
	if !ok {
		return []string{}, nil
	}

	tags := make([]string, len(tagsRaw))
	for i, t := range tagsRaw {
		if s, ok := t.(string); ok {
			tags[i] = s
		}
	}
	return tags, nil
}

// GetConfig returns the current RAG configuration.
// Response: {"cosine_top_k": 20, "cosine_min_p": 0.15, "mmr_top_k": 5,
//
//	"mmr_lambda": 0.7, "cosine_enabled": true, "mmr_enabled": true}
func (c *Connector) GetConfig(ctx context.Context) (map[string]interface{}, error) {
	result, err := c.getJSON(ctx, "/config")
	if err != nil {
		return nil, fmt.Errorf("rag get config failed: %w", err)
	}
	return result, nil
}

// SetConfig updates the RAG configuration.
// Only fields present in the request map are updated (partial update).
// Supported keys:
//   - "cosine_top_k" (int)     - Number of top chunks to retrieve
//   - "cosine_min_p" (float32) - Minimum cosine similarity threshold
//   - "mmr_top_k"    (int)     - Number of top MMR results to return
//   - "mmr_lambda"   (float32) - MMR lambda (0.0=pure diversity, 1.0=pure relevance)
//   - "cosine_enabled" (bool)  - Enable/disable cosine similarity search
//   - "mmr_enabled"    (bool)  - Enable/disable MMR diversity selection
func (c *Connector) SetConfig(ctx context.Context, cfg map[string]interface{}) error {
	_, err := c.postJSON(ctx, "/config", cfg)
	if err != nil {
		return fmt.Errorf("rag set config failed: %w", err)
	}
	return nil
}

// ---- LLM Tool Integration ----

// GetRAGToolHandler returns a handler compatible with orcollm.ToolHandler
// that can be registered directly with an agent.
// Tags uses OR logic: chunks matching any of the provided tags are returned.
//
//	agent.AddTool("rag_search", ragSrv.GetRAGToolHandler([]string{"finance"}, 4096))
func (c *Connector) GetRAGToolHandler(tags []string, maxTokens int) func(ctx context.Context, args map[string]interface{}) (interface{}, error) {
	return func(ctx context.Context, args map[string]interface{}) (interface{}, error) {
		query, ok := args["query"].(string)
		if !ok || query == "" {
			return nil, fmt.Errorf("missing or invalid 'query' parameter")
		}
		return c.Search(ctx, query, tags, maxTokens)
	}
}

// GetRAGToolParameters returns the tool schema for the RAG search tool.
func (c *Connector) GetRAGToolParameters() map[string]interface{} {
	return map[string]interface{}{
		"query": map[string]interface{}{
			"type":        "string",
			"description": "The search query",
			"required":    true,
		},
	}
}

// GetExploreKnowledgeHandler returns a handler compatible with orcollm.ToolHandler
// that can be registered directly with an agent.
// Tags are scoped by the developer at call time (not from the LLM).
// When tags are provided, only documents matching any of them are returned (OR logic).
//
//	agent.AddTool("list_documents", ragConn.GetExploreKnowledgeHandler([]string{"finance"}))
func (c *Connector) GetExploreKnowledgeHandler(tags []string) func(ctx context.Context, args map[string]interface{}) (interface{}, error) {
	return func(ctx context.Context, args map[string]interface{}) (interface{}, error) {
		return c.ListDocuments(ctx, tags)
	}
}

// GetExploreKnowledgeParameters returns the tool schema for the explore_knowledge tool.
func (c *Connector) GetExploreKnowledgeParameters() map[string]interface{} {
	return map[string]interface{}{}
}

// GetDocumentToolHandler returns a handler compatible with orcollm.ToolHandler
// that can be registered directly with an agent.
// The LLM uses doc_id (and optionally section_id) from search results to retrieve content.
//
//	agent.AddTool("get_document", ragConn.GetDocumentToolHandler())
func (c *Connector) GetDocumentToolHandler() func(ctx context.Context, args map[string]interface{}) (interface{}, error) {
	return func(ctx context.Context, args map[string]interface{}) (interface{}, error) {
		docID, ok := args["doc_id"].(string)
		if !ok || docID == "" {
			return nil, fmt.Errorf("missing or invalid 'doc_id' parameter")
		}

		sectionID := -1
		if secID, ok := args["section_id"]; ok && secID != nil {
			switch v := secID.(type) {
			case int:
				sectionID = v
			case float64:
				sectionID = int(v)
			case string:
				if parsed, err := strconv.Atoi(v); err == nil {
					sectionID = parsed
				}
			}
			return c.GetDocumentSection(ctx, docID, sectionID)
		} else {
			return c.GetDocument(ctx, docID)
		}
	}
}

// GetDocumentToolParameters returns the tool schema for the get_document tool.
func (c *Connector) GetDocumentToolParameters() map[string]interface{} {
	return map[string]interface{}{
		"doc_id": map[string]interface{}{
			"type":        "string",
			"description": "The document ID (from search results)",
			"required":    true,
		},
		"section_id": map[string]interface{}{
			"type":        "number",
			"description": "Optional section index to retrieve (omit for full document)",
		},
	}
}

// ---- Internal Helpers ----

func (c *Connector) postJSON(ctx context.Context, path string, body interface{}) (map[string]interface{}, error) {
	jsonBody, err := json.Marshal(body)
	if err != nil {
		return nil, fmt.Errorf("marshal request: %w", err)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+path, bytes.NewReader(jsonBody))
	if err != nil {
		return nil, fmt.Errorf("create request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json; charset=utf-8")

	resp, err := c.client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("http post: %w", err)
	}
	defer resp.Body.Close()

	return decodeResponse(resp)
}
func (c *Connector) postJSON2(ctx context.Context, path string, body, retV interface{}) error {
	jsonBody, err := json.Marshal(body)
	if err != nil {
		return fmt.Errorf("marshal request: %w", err)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+path, bytes.NewReader(jsonBody))
	if err != nil {
		return fmt.Errorf("create request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json; charset=utf-8")

	resp, err := c.client.Do(req)
	if err != nil {
		return fmt.Errorf("http post: %w", err)
	}
	defer resp.Body.Close()

	return decodeResponse2(resp, retV)
}
func (c *Connector) getJSON(ctx context.Context, path string) (map[string]interface{}, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.baseURL+path, nil)
	if err != nil {
		return nil, fmt.Errorf("create request: %w", err)
	}

	resp, err := c.client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("http get: %w", err)
	}
	defer resp.Body.Close()

	return decodeResponse(resp)
}

func decodeResponse(resp *http.Response) (map[string]interface{}, error) {
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, fmt.Errorf("read response body: %w", err)
	}

	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("http %d: %s", resp.StatusCode, string(body))
	}

	var result map[string]interface{}
	if err := json.Unmarshal(body, &result); err != nil {
		return nil, fmt.Errorf("unmarshal response: %w: %s", err, string(body))
	}
	return result, nil
}

func decodeResponse2(resp *http.Response, retV any) error {
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return fmt.Errorf("read response body: %w", err)
	}

	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("http %d: %s", resp.StatusCode, string(body))
	}

	if err := json.Unmarshal(body, retV); err != nil {
		return fmt.Errorf("unmarshal response: %w: %s", err, string(body))
	}
	return nil
}
