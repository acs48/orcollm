// orcollm - Go LLM orchestration library for OpenAI-compatible APIs.
// Copyright (c) 2026 Carlo Seghi (https://github.com/acs48)
// SPDX-License-Identifier: MIT
// Project: https://github.com/acs48/orcollm
// Licensed under the MIT License; see the LICENSE file for details.

package raghttp

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"path/filepath"
	"time"

	"github.com/acs48/orcollm/rag"
)

// RAGServerHTTP exposes a rag.RAGServer over HTTP so that WASM clients
// (and any other HTTP-speaking client) can use RAG functionality without
// direct access to SQLite or the filesystem.
type RAGServerHTTP struct {
	timeout time.Duration
	rag     *rag.RAGServer
}

// New creates a new HTTP wrapper around an existing RAGServer.
func New(ragSrv *rag.RAGServer, timeout time.Duration) *RAGServerHTTP {
	return &RAGServerHTTP{
		timeout: timeout,
		rag:     ragSrv,
	}
}

// RegisterRoutes registers all RAG routes on the provided mux.
// Use this to compose RAG with other services on a single port.
//
// Example:
//
//	srv := orpc.New("127.0.0.1:9090")
//	ragHTTP.RegisterRoutes(srv.Mux(), "docs")
//	go srv.Start(ctx)
func (s *RAGServerHTTP) RegisterRoutes(mux *http.ServeMux, dbName string) {
	prefix := "/api/rag/"
	if dbName != "" {
		prefix += dbName + "/"
	}
	mux.HandleFunc(prefix+"search", s.handleSearch)
	mux.HandleFunc(prefix+"add_document", s.handleAddDocument)
	mux.HandleFunc(prefix+"get_document", s.handleGetDocument)
	mux.HandleFunc(prefix+"explore", s.handleExplore)
	mux.HandleFunc(prefix+"delete", s.handleDelete)
	mux.HandleFunc(prefix+"count", s.handleCount)
	mux.HandleFunc(prefix+"health", s.handleHealth)
	mux.HandleFunc(prefix+"tags", s.handleListTags)
	mux.HandleFunc(prefix+"config", s.handleConfig)
}

type configRequest struct {
	CosineTopK   *int     `json:"cosine_top_k,omitempty"`
	CosineMinP   *float32 `json:"cosine_min_p,omitempty"`
	MMRTopK      *int     `json:"mmr_top_k,omitempty"`
	MMRLambda    *float32 `json:"mmr_lambda,omitempty"`
	CosineEnable *bool    `json:"cosine_enabled,omitempty"`
	MMREnable    *bool    `json:"mmr_enabled,omitempty"`
}

// ---- Handlers ----

func writeJSON(w http.ResponseWriter, status int, v interface{}) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(v)
}

func writeError(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]interface{}{
		"error": msg,
	})
}

type searchRequest struct {
	Query     string   `json:"query"`
	Tags      []string `json:"tags,omitempty"`
	MaxTokens int      `json:"max_tokens,omitempty"`
}

// handleSearch - POST /api/rag/search
// Body: {"query": "...", "tags": ["finance", "hr"], "max_tokens": 4096}
// Tags uses OR logic: chunks matching any of the provided tags are returned.
func (s *RAGServerHTTP) handleSearch(w http.ResponseWriter, r *http.Request) {
	// Use the request's context so client-side cancellations/timeout propagate
	ctx := r.Context()
	if s.timeout > 0 {
		ctx2, cnl := context.WithTimeout(ctx, s.timeout)
		defer cnl()
		ctx = ctx2
	}

	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}

	var req searchRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid JSON")
		return
	}
	if req.Query == "" {
		writeError(w, http.StatusBadRequest, "query is required")
		return
	}

	result, err := s.rag.Search(ctx, req.Query, req.Tags, req.MaxTokens)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}

	writeJSON(w, http.StatusOK, result)
}

type addDocumentRequest struct {
	Source string           `json:"source"`
	Data   string           `json:"data,omitempty"` // base64-encoded file content
	Meta   *rag.DocMetadata `json:"metadata,omitempty"`
}

// handleAddDocument - POST /api/rag/add_document
// Body: {"source": "/path/to/file.pdf", "metadata": {"tags": ["finance"]}}
func (s *RAGServerHTTP) handleAddDocument(w http.ResponseWriter, r *http.Request) {
	// Use the request's context so client-side cancellations/timeout propagate
	ctx := r.Context()
	if s.timeout > 0 {
		ctx2, cnl := context.WithTimeout(ctx, s.timeout)
		defer cnl()
		ctx = ctx2
	}

	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}

	var req addDocumentRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid JSON")
		return
	}
	if req.Source == "" {
		writeError(w, http.StatusBadRequest, "source is required")
		return
	}

	// If base64 data was provided, extract text
	if req.Data == "" {
		writeError(w, http.StatusBadRequest, "data is required")
		return
	}
	data, err := base64.StdEncoding.DecodeString(req.Data)
	if err != nil {
		writeError(w, http.StatusBadRequest, fmt.Sprintf("invalid base64 data: %v", err))
		return
	}

	// Use UploadDocument path: extract, chunk, embed, store directly
	if err := s.rag.AddDocumentFromContent(ctx, filepath.Base(req.Source), data, req.Meta); err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}

	writeJSON(w, http.StatusOK, map[string]interface{}{
		"ok":     true,
		"source": req.Source,
	})
}

type getDocumentRequest struct {
	DocID     string `json:"doc_id"`
	SectionID *int   `json:"section_id,omitempty"`
}

// handleGetDocument - POST /api/rag/get_document
// Body: {"doc_id": "...", "section_id": 0}
func (s *RAGServerHTTP) handleGetDocument(w http.ResponseWriter, r *http.Request) {
	// Use the request's context so client-side cancellations/timeout propagate
	ctx := r.Context()
	if s.timeout > 0 {
		ctx2, cnl := context.WithTimeout(ctx, s.timeout)
		defer cnl()
		ctx = ctx2
	}

	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}

	var req getDocumentRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid JSON")
		return
	}
	if req.DocID == "" {
		writeError(w, http.StatusBadRequest, "doc_id is required")
		return
	}

	if req.SectionID == nil {
		result, err := s.rag.GetDocument(ctx, req.DocID)
		if err != nil {
			writeError(w, http.StatusInternalServerError, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, result)
	} else {
		result, err := s.rag.GetDocumentSection(ctx, req.DocID, *req.SectionID)
		if err != nil {
			writeError(w, http.StatusInternalServerError, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, result)
	}
}

// handleExplore - POST /api/rag/explore
// POST with {"tags": ["a","b"]} filters using OR logic.
func (s *RAGServerHTTP) handleExplore(w http.ResponseWriter, r *http.Request) {
	// Use the request's context so client-side cancellations/timeout propagate
	ctx := r.Context()
	if s.timeout > 0 {
		ctx2, cnl := context.WithTimeout(ctx, s.timeout)
		defer cnl()
		ctx = ctx2
	}

	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}

	var tags []string

	var req struct {
		Tags []string `json:"tags,omitempty"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err == nil && len(req.Tags) > 0 {
		tags = req.Tags
	}

	docs, err := s.rag.ListDocuments(ctx, tags)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}

	writeJSON(w, http.StatusOK, docs)
}

type deleteRequest struct {
	DocID string `json:"doc_id"`
}

// handleDelete - POST /api/rag/delete
// Body: {"doc_id": "..."}
func (s *RAGServerHTTP) handleDelete(w http.ResponseWriter, r *http.Request) {
	// Use the request's context so client-side cancellations/timeout propagate
	ctx := r.Context()
	if s.timeout > 0 {
		ctx2, cnl := context.WithTimeout(ctx, s.timeout)
		defer cnl()
		ctx = ctx2
	}

	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}

	var req deleteRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid JSON")
		return
	}
	if req.DocID == "" {
		writeError(w, http.StatusBadRequest, "doc_id is required")
		return
	}

	if err := s.rag.DeleteDocument(ctx, req.DocID); err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}

	writeJSON(w, http.StatusOK, map[string]interface{}{
		"ok":     true,
		"doc_id": req.DocID,
	})
}

// handleCount - GET /api/rag/count
func (s *RAGServerHTTP) handleCount(w http.ResponseWriter, r *http.Request) {
	// Use the request's context so client-side cancellations/timeout propagate
	ctx := r.Context()
	if s.timeout > 0 {
		ctx2, cnl := context.WithTimeout(ctx, s.timeout)
		defer cnl()
		ctx = ctx2
	}

	if r.Method != http.MethodGet {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}

	chunks, docs, err := s.rag.Count(ctx)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}

	writeJSON(w, http.StatusOK, map[string]interface{}{
		"chunks":    chunks,
		"documents": docs,
	})
}

// handleHealth - GET /api/rag/health
func (s *RAGServerHTTP) handleHealth(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, map[string]interface{}{
		"status": "ok",
	})
}

// handleListTags - GET /api/rag/tags
// Returns all unique tags from document metadata.
func (s *RAGServerHTTP) handleListTags(w http.ResponseWriter, r *http.Request) {
	// Use the request's context so client-side cancellations/timeout propagate
	ctx := r.Context()
	if s.timeout > 0 {
		ctx2, cnl := context.WithTimeout(ctx, s.timeout)
		defer cnl()
		ctx = ctx2
	}

	if r.Method != http.MethodGet {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}

	tags, err := s.rag.ListTags(ctx)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}

	if tags == nil {
		tags = []string{}
	}

	writeJSON(w, http.StatusOK, map[string]interface{}{
		"count": len(tags),
		"tags":  tags,
	})
}

// handleConfig - GET /api/rag/config (get current config)
//   - POST /api/rag/config (update config, partial updates allowed)
func (s *RAGServerHTTP) handleConfig(w http.ResponseWriter, r *http.Request) {
	switch r.Method {
	case http.MethodGet:
		s.handleGetConfig(w, r)
	case http.MethodPost:
		s.handleSetConfig(w, r)
	default:
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
	}
}

// handleGetConfig returns the current RAG configuration.
func (s *RAGServerHTTP) handleGetConfig(w http.ResponseWriter, r *http.Request) {
	cfg := s.rag.GetConfig()
	writeJSON(w, http.StatusOK, cfg)
}

// handleSetConfig updates the RAG configuration.
// Only fields present in the request body are updated (partial update).
func (s *RAGServerHTTP) handleSetConfig(w http.ResponseWriter, r *http.Request) {
	var req configRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid JSON")
		return
	}

	// Start from current config and overlay provided fields.
	current := s.rag.GetConfig()

	if req.CosineTopK != nil {
		current.CosineTopK = *req.CosineTopK
	}
	if req.CosineMinP != nil {
		current.CosineMinP = *req.CosineMinP
	}
	if req.MMRTopK != nil {
		current.MMRTopK = *req.MMRTopK
	}
	if req.MMRLambda != nil {
		current.MMRLambda = *req.MMRLambda
	}
	if req.CosineEnable != nil {
		current.CosineEnable = *req.CosineEnable
	}
	if req.MMREnable != nil {
		current.MMREnable = *req.MMREnable
	}

	s.rag.SetConfig(current)
	writeJSON(w, http.StatusOK, map[string]interface{}{"ok": true})
}
