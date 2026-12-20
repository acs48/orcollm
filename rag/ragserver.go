// orcollm - Go LLM orchestration library for OpenAI-compatible APIs.
// Copyright (c) 2026 Carlo Seghi (https://github.com/acs48)
// SPDX-License-Identifier: MIT
// Project: https://github.com/acs48/orcollm
// Licensed under the MIT License; see the LICENSE file for details.

package rag

import (
	"context"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"

	"github.com/acs48/logutil"
	"github.com/acs48/orcollm"
	"github.com/acs48/orcollm/rag/extract"
)

// closeResult is returned by Close() to indicate which components were
// closed successfully and which failed. The caller can inspect the Errors
// slice to decide whether to log or retry.
type closeResult struct {
	Errors []error
}

// Error implements the error interface for closeResult.
func (c *closeResult) Error() string {
	if len(c.Errors) == 0 {
		return "closed successfully"
	}
	parts := make([]string, len(c.Errors))
	for i, err := range c.Errors {
		parts[i] = err.Error()
	}
	return strings.Join(parts, "; ")
}

const logSign = "rag"

// RAGServer is the main RAG client that coordinates all components.
// All component fields are protected by mu to allow safe concurrent access
// (e.g., UI changes RAG settings while a document is being indexed).
type RAGServer struct {
	mu sync.RWMutex

	Embedder *EmbeddingClient
	Store    *Store
	Chunker  *Chunker

	// Optional components (nil = disabled)
	CosineSimilarity *CosineSimilarity
	MMRSelector      *MMRSelector
}

// NewClientWithDefaults creates a new RAG client with default configuration
func NewRAGServer(embedder *EmbeddingClient, store *Store, chunker *Chunker, cosineSimilarity *CosineSimilarity, mmrSelector *MMRSelector) (*RAGServer, error) {
	logutil.Debug(logSign, "creating new RAGServer")

	if embedder == nil {
		return nil, fmt.Errorf("embedder cannot be nil: %w", fmt.Errorf("invalid configuration"))
	}

	if store == nil {
		return nil, fmt.Errorf("store cannot be nil: %w", fmt.Errorf("invalid configuration"))
	}

	if chunker == nil {
		chunker = NewDefaultChunker()
	}

	if cosineSimilarity == nil {
		cosineSimilarity = EmptyCosineSimilarity()
	}

	if mmrSelector == nil {
		mmrSelector = EmptyMMRSelector()
	}

	retV := &RAGServer{
		Embedder:         embedder,
		Store:            store,
		Chunker:          chunker,
		CosineSimilarity: cosineSimilarity,
		MMRSelector:      mmrSelector,
	}

	return retV, nil
}

// AddDocument reads a file or fetches a URL, extracts raw text, and delegates
// to AddDocumentFromText for chunking, embedding, and storage.
// metadata is optional (nil = empty metadata). If provided, its Tags field is used
// for search scoping (replacing the legacy single-tag approach).
func (c *RAGServer) AddDocument(ctx context.Context, source string, metadata *DocMetadata) error {
	logutil.Debug(logSign, "AddDocument: %s", source)
	tags := "none"
	if metadata != nil && len(metadata.Tags) > 0 {
		tags = strings.Join(metadata.Tags, ", ")
	}
	logutil.Info(logSign, "adding document: %s (tags: %s)", source, tags)

	var content []byte
	var err error

	if strings.HasPrefix(source, "http://") || strings.HasPrefix(source, "https://") {
		content = extract.ExtractHTMLURL(source)
	} else {
		content, err = os.ReadFile(source)
		if err != nil {
			logutil.Error(logSign, "orcollm: failed to read file %s: %v", source, err)
			return fmt.Errorf("failed to read file: %w", err)
		}
	}

	return c.AddDocumentFromContent(ctx, filepath.Base(source), content, metadata)
}

// AddDocumentFromContent adds a document to the RAG index using raw text.
// It always runs the text through the chunker and embedder pipeline.
// The source parameter is used as the document identifier/source label.
// This is the core ingestion method called by both AddDocument and direct text uploads.
func (c *RAGServer) AddDocumentFromContent(ctx context.Context, source string, content []byte, metadata *DocMetadata) error {
	logutil.Debug(logSign, "AddDocumentFromContent: %s", source)

	var text string

	ext := filepath.Ext(source)
	switch strings.ToLower(ext) {
	case ".html", ".htm":
		text = extract.ExtractHTML(content)
	case ".txt":
		text = extract.ExtractText(content)
	case ".md":
		text = extract.ExtractMarkdown(content)
	case ".docx":
		text = extract.ExtractDocx(content)
	case ".pdf":
		text = extract.ExtractPDF(content)
	default:
		text = extract.ExtractText(content)
	}

	tags := "none"
	if metadata != nil && len(metadata.Tags) > 0 {
		tags = strings.Join(metadata.Tags, ", ")
	}
	logutil.Info(logSign, "adding document from text: %s (tags: %s)", source, tags)

	text = strings.TrimSpace(text)
	if len(text) == 0 {
		err := fmt.Errorf("no text extracted from %s: %w", source, fmt.Errorf("empty document"))
		logutil.Warn(logSign, "orcollm: %v", err)
		return err
	}

	sourceLabel := source
	if !strings.HasPrefix(source, "http://") && !strings.HasPrefix(source, "https://") {
		sourceLabel = filepath.Base(source)
	}
	text = fmt.Sprintf("Source: %s\n\n%s", sourceLabel, text)

	// Snapshot chunker under read lock (chunking is CPU-only and fast)
	chunker := c.getChunker()
	// Single chunking pass: ChunkWithSections handles section splitting and chunking
	chunkResults, sections := chunker.ChunkWithSections(text)
	if len(chunkResults) == 0 {
		sections = []string{text}
	}

	doc := &Document{
		DocumentTitle: DocumentTitle{
			ID:       GenerateDocID(source, text),
			Source:   source,
			Metadata: metadata,
		},

		Content:  text,
		Sections: sections,
	}

	// Collect all chunk texts for batch embedding
	chunkTexts := make([]string, len(chunkResults))
	for i, cr := range chunkResults {
		chunkTexts[i] = cr.Content
	}

	// Snapshot embedder under read lock so the pointer stays valid across the HTTP call
	embedder := c.getEmbedder()
	// Batch embed all chunks in a single API call (ingestion uses background context)
	embeddings, err := embedder.EmbedBatch(ctx, chunkTexts)
	if err != nil {
		return fmt.Errorf("failed to batch embed chunks: %w", err)
	}

	// Build chunks from batch embeddings
	chunks := make([]*Chunk, len(chunkResults))
	for i, cr := range chunkResults {
		chunks[i] = &Chunk{
			ID:           GenerateChunkID(doc.ID, i),
			Content:      cr.Content,
			Embedding:    embeddings[i],
			SectionIndex: cr.SectionIndex,
			Source:       source,
			DocID:        doc.ID,
			Index:        i,
			Metadata:     metadata,
		}
	}

	if err := c.Store.InsertDocumentAndChunks(ctx, doc, chunks); err != nil {
		logutil.Error(logSign, "orcollm: failed to insert document %s (%d chunks): %v", source, len(chunks), err)
		return fmt.Errorf("failed to insert document and chunks: %w", err)
	}

	logutil.Info(logSign, "orcollm: document added: %s (%d chunks, %d sections)", source, len(chunks), len(doc.Sections))
	return nil
}

// ============================================================================
// Base search functions
// ============================================================================

// searchByCosineSimilarity searches the RAG index for relevant chunks
func (c *RAGServer) searchByCosineSimilarity(ctx context.Context, query string, tags []string) ([]*SearchResult, error) {
	logutil.Debug(logSign, "searchByCosineSimilarity: %q", query)
	cs := c.getCosineSimilarity()
	if cs == nil {
		return nil, fmt.Errorf("cosine similarity search unset: %w", fmt.Errorf("invalid configuration"))
	}
	if !cs.Enabled {
		return nil, fmt.Errorf("cosine similarity search disabled: %w", fmt.Errorf("invalid configuration"))
	}
	topK := cs.TopK
	minP := cs.MinP

	logutil.Debug(logSign, "orcollm: searching query: %q (topK: %d)", query, topK)

	// Check for context cancellation before embedding
	select {
	case <-ctx.Done():
		return nil, ctx.Err()
	default:
	}

	embedder := c.getEmbedder()
	embedding, err := embedder.Embed(ctx, query)
	if err != nil {
		logutil.Error(logSign, "orcollm: failed to embed search query: %v", err)
		return nil, fmt.Errorf("failed to embed query: %w", err)
	}

	// Check for context cancellation before store search
	select {
	case <-ctx.Done():
		return nil, ctx.Err()
	default:
	}

	results, err := c.Store.Search(ctx, embedding, topK, minP, tags)
	if err != nil {
		logutil.Error(logSign, "orcollm: store search failed: %v", err)
		return nil, fmt.Errorf("failed to search: %w", err)
	}

	logutil.Debug(logSign, "orcollm: search returned %d results", len(results))

	return results, nil
}

// mmrSelect selects top-K diverse results using MMR.
// lambda=1.0 → pure relevance, lambda=0.0 → pure diversity.
func (c *RAGServer) mmrSelect(results []*SearchResult) ([]*SearchResult, error) {
	mmr := c.getMMRSelector()
	if mmr == nil {
		return nil, fmt.Errorf("mmr select not set: %w", fmt.Errorf("invalid configuration"))
	}
	if !mmr.Enabled {
		return nil, fmt.Errorf("mmr select search disabled: %w", fmt.Errorf("invalid configuration"))
	}
	if len(results) == 0 {
		return results, nil
	}
	logutil.Debug(logSign, "mmrSelect: %d results, topK: %d, lambda: %.2f", len(results), mmr.TopK, mmr.Lambda)

	topK := mmr.TopK
	lambda := mmr.Lambda

	if topK >= len(results) {
		return results, nil
	}

	selected := make([]*SearchResult, 0, topK)
	remaining := make([]*SearchResult, len(results))
	copy(remaining, results)

	for len(selected) < topK && len(remaining) > 0 {
		bestIdx := -1
		bestScore := float32(-math.MaxFloat32)

		for i, candidate := range remaining {
			// Relevance score (cosine similarity to query)
			relevance := candidate.Similarity

			// Diversity penalty: maximum similarity to any already-selected result
			diversityPenalty := float32(0)
			if len(selected) > 0 {
				maxSimToSelected := float32(-math.MaxFloat32)
				for _, sel := range selected {
					sim, err := cosineSimilarity(candidate.Chunk.Embedding, sel.Chunk.Embedding)
					if err != nil {
						return nil, err
					}
					if sim > maxSimToSelected {
						maxSimToSelected = sim
					}
				}
				diversityPenalty = maxSimToSelected
			}

			// MMR score: lambda * relevance - (1-lambda) * diversity_penalty
			mmrScore := lambda*relevance - (1-lambda)*diversityPenalty
			if mmrScore > bestScore {
				bestScore = mmrScore
				bestIdx = i
			}
		}

		selected = append(selected, remaining[bestIdx])
		remaining = append(remaining[:bestIdx], remaining[bestIdx+1:]...)
	}

	// Assign ranks
	for i := range selected {
		selected[i].Rank = i + 1
	}

	return selected, nil
}

// Search performs search, applies re-ranking, and formats results.
// callback is optional - pass nil if streaming callbacks are not needed.
// ctx is used for cancellation/timeout propagation during the search operation.
// tags uses OR logic: chunks matching any of the provided tags are returned.
func (c *RAGServer) Search(ctx context.Context, query string, tags []string, maxTokens int) (*SearchResults, error) {
	topK := 0
	if cs := c.getCosineSimilarity(); cs != nil {
		topK = cs.TopK
	}
	logutil.Debug(logSign, "Search: %q (topK: %d, tags: %v, maxTokens: %d)", query, topK, tags, maxTokens)
	if c.getCosineSimilarity() == nil {
		return nil, fmt.Errorf("no criteria for search set: %w", fmt.Errorf("invalid configuration"))
	}

	// Validate context - use background context if nil
	if ctx == nil {
		ctx = context.Background()
	}

	// Always run cosine similarity search
	results, err := c.searchByCosineSimilarity(ctx, query, tags)
	if err != nil {
		return nil, err
	}

	if c.getMMRSelector() != nil && c.getMMRSelector().Enabled {
		// Check for context cancellation before MMR selection
		select {
		case <-ctx.Done():
			return nil, fmt.Errorf("search cancelled during MMR selection: %w", ctx.Err())
		default:
		}
		r, e := c.mmrSelect(results)
		if e != nil {
			return nil, fmt.Errorf("MMR selection failed: %w", e)
		}
		results = r
	}

	// expand results and strip embeddings
	if maxTokens > 0 && len(results) > 0 {
		for _, r := range results {
			r.Chunk.Embedding = nil // strip out embeddings from results!

			tokR := maxTokens / len(results)
			newC, newT, e := c.ExpandToMaxTokens(ctx, r.Chunk.DocID, r.Chunk.SectionIndex, tokR)
			if e != nil {
				logutil.Warn(logSign, "orcollm: failed to expand chunk %s: %v", r.Chunk.ID, e)
				// Keep original chunk content on expansion failure
				continue
			}
			if newT <= tokR {
				r.Chunk.Content = newC
			}
		}
	}

	return &SearchResults{
		Query:      query,
		Results:    results,
		TotalFound: len(results),
	}, nil
}

func (c *RAGServer) SearchAsTool(ctx context.Context, query string, tags []string, maxTokens int) (map[string]any, error) {
	r, e := c.Search(ctx, query, tags, maxTokens)
	if e != nil {
		return nil, fmt.Errorf("search failed: %w", e)
	}

	return FormatResults(r, maxTokens), nil
}

// FormatResults formats reranked results according to the token budget.
func FormatResults(results *SearchResults, maxTokens int) map[string]any {
	totalTokens := 0
	for _, r := range results.Results {
		totalTokens += EstimateTokens(r.Chunk.Content)
	}

	fits := maxTokens <= 0 || totalTokens <= maxTokens

	formatted := make([]map[string]any, len(results.Results))
	for i, r := range results.Results {
		if fits {
			formatted[i] = map[string]any{
				"rank":       r.Rank,
				"similarity": r.Similarity,
				"content":    r.Chunk.Content,
				"filename":   ExtractFilename(r.Chunk.Source),
				"metadata":   r.Chunk.Metadata,
				"source_id":  r.Chunk.DocID,
				"section_id": r.Chunk.SectionIndex,
			}
		} else {
			formatted[i] = map[string]any{
				"rank":       r.Rank,
				"similarity": r.Similarity,
				"filename":   ExtractFilename(r.Chunk.Source),
				"metadata":   r.Chunk.Metadata,
				"source_id":  r.Chunk.DocID,
				"section_id": r.Chunk.SectionIndex,
			}
		}
	}

	return map[string]any{
		"query":   results.Query,
		"count":   len(formatted),
		"total":   results.TotalFound,
		"results": formatted,
		"hint": func() string {
			if fits {
				return "content included (marked with ...)"
			}
			return "content omitted (too large), use get_document(source_id, section_id) to read"
		}(),
	}
}

// ============================================================================
// Tool definition function
// ============================================================================

// GetRAGToolHandler returns a tool handler which can be registered as an Agent tool.
// The caller's context (with deadlines/cancellation) is propagated through the search pipeline.
// tags uses OR logic: chunks matching any of the provided tags are returned.
func (c *RAGServer) GetRAGToolHandler(tags []string, maxTokens int) orcollm.ToolHandler {
	return func(ctx context.Context, args map[string]any) (any, error) {
		query, ok := args["query"].(string)
		if !ok || query == "" {
			return nil, fmt.Errorf("missing or invalid 'query' parameter: %w", fmt.Errorf("invalid tool arguments"))
		}

		result, err := c.SearchAsTool(ctx, query, tags, maxTokens)
		if err != nil {
			return nil, fmt.Errorf("tool execution failed: %w", err)
		}
		return result, nil
	}
}

// GetRAGToolParameters returns the tool schema for the RAG search tool.
func (c *RAGServer) GetRAGToolParameters() map[string]any {
	return map[string]any{
		"query": map[string]any{"type": "string", "description": "The search query", "required": true},
	}
}

// GetDocumentToolHandler returns a tool handler for retrieving full document or section content.
// Monitors context cancellation before and after database I/O operations.
func (c *RAGServer) GetDocumentToolHandler() orcollm.ToolHandler {
	return func(ctx context.Context, args map[string]any) (any, error) {
		docID, ok := args["doc_id"].(string)
		if !ok || docID == "" {
			return nil, fmt.Errorf("missing or invalid 'doc_id' parameter: %w", fmt.Errorf("invalid tool arguments"))
		}

		if secID, ok := args["section_id"]; ok && secID != nil {
			sectionID := 0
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
			sec, err := c.GetDocumentSection(ctx, docID, sectionID)
			if err != nil {
				return nil, err
			}
			return sec, err
		} else {
			doc, err := c.GetDocument(ctx, docID)
			if err != nil {
				return nil, err
			}
			return doc, err
		}
	}
}

// GetDocumentToolParameters returns the tool schema for the get_document tool.
func (c *RAGServer) GetDocumentToolParameters() map[string]any {
	return map[string]any{
		"doc_id":     map[string]any{"type": "string", "description": "The document ID (from search results)", "required": true},
		"section_id": map[string]any{"type": "number", "description": "Optional section index to retrieve (omit for full document)"},
	}
}

// GetExploreKnowledgeHandler returns a tool handler for listing available document titles.
// Tags are scoped by the developer at call time (not from the LLM).
// When tags are provided, only documents matching any of them are returned (OR logic).
// Monitors context cancellation before and after database I/O operations.
func (c *RAGServer) GetExploreKnowledgeHandler(tags []string) orcollm.ToolHandler {
	return func(ctx context.Context, args map[string]any) (any, error) {
		var titles []DocumentTitle
		var err error

		titles, err = c.Store.ListDocumentTitlesByTags(ctx, tags)
		if err != nil {
			return nil, fmt.Errorf("failed to list documents from store: %w", err)
		}

		list := make([]map[string]any, len(titles))
		for i, t := range titles {
			list[i] = map[string]any{
				"id":       t.ID,
				"source":   t.Source,
				"metadata": t.Metadata,
			}
		}

		return map[string]any{
			"count":     len(list),
			"documents": list,
		}, nil
	}
}

// GetExploreKnowledgeParameters returns the tool schema for the explore_knowledge tool.
func (c *RAGServer) GetExploreKnowledgeParameters() map[string]any {
	return map[string]any{}
}

// ============================================================================
// Context Retrieval Helpers
// ============================================================================

// GetSectionsRange retrieves a range of sections concatenated with "\n\n" separators.
func (c *RAGServer) GetSectionsRange(ctx context.Context, docID string, start, end int) (string, error) {
	logutil.Debug(logSign, "GetSectionsRange: docID=%s, range=[%d, %d]", docID, start, end)
	doc, err := c.Store.GetDocument(ctx, docID)
	if err != nil {
		return "", fmt.Errorf("document %s not found: %w", docID, err)
	}
	if start < 0 {
		start = 0
	}
	if end >= len(doc.Sections) {
		end = len(doc.Sections) - 1
	}
	if start > end {
		return "", fmt.Errorf("section range %d-%d invalid (start > end)", start, end)
	}
	return strings.Join(doc.Sections[start:end+1], "\n\n"), nil
}

// EstimateTokens provides a rough estimate of the number of tokens in a string. simple character-based approximation
func EstimateTokens(text string) int {
	logutil.Debug(logSign, "EstimateTokens: %d characters", len(text))
	if len(text) == 0 {
		return 0
	}
	return (len(text) + 3) / 4
}

// ExtractFilename extracts the filename from a source path or URL.
// For URLs, it returns the full URL. For file paths, it returns the base filename.
func ExtractFilename(source string) string {
	if strings.HasPrefix(source, "http://") || strings.HasPrefix(source, "https://") {
		return source
	}
	return filepath.Base(source)
}

// ExpandToMaxTokens retrieves sections around a starting section until maxTokens.
func (c *RAGServer) ExpandToMaxTokens(ctx context.Context, docID string, sectionIndex int, maxTokens int) (string, int, error) {
	logutil.Debug(logSign, "ExpandToMaxTokens: docID=%s, sectionIndex=%d, maxTokens=%d", docID, sectionIndex, maxTokens)
	doc, err := c.Store.GetDocument(ctx, docID)
	if err != nil {
		return "", 0, fmt.Errorf("document %s not found: %w", docID, err)
	}
	if sectionIndex < 0 || sectionIndex >= len(doc.Sections) {
		return "", 0, fmt.Errorf("section index %d out of range [0, %d)", sectionIndex, len(doc.Sections))
	}

	var indices []int
	indices = append(indices, sectionIndex)
	currentTokens := EstimateTokens(doc.Sections[sectionIndex])

	if currentTokens < maxTokens {

		left := sectionIndex - 1
		right := sectionIndex + 1
		goLeft := true

		for left >= 0 || right < len(doc.Sections) {
			var idx int
			if goLeft && left >= 0 {
				idx = left
			} else if !goLeft && right < len(doc.Sections) {
				idx = right
			} else if left >= 0 {
				idx = left
			} else if right < len(doc.Sections) {
				idx = right
			} else {
				break
			}

			candidateTokens := EstimateTokens(doc.Sections[idx])
			if currentTokens+candidateTokens+1 > maxTokens {
				break
			}

			indices = append(indices, idx)
			currentTokens += candidateTokens + 1

			if idx == left {
				left--
			} else {
				right++
			}
			goLeft = !goLeft
		}
	}

	minIdx := indices[0]
	maxIdx := indices[0]
	for _, i := range indices {
		if i < minIdx {
			minIdx = i
		}
		if i > maxIdx {
			maxIdx = i
		}
	}

	result, err := c.GetSectionsRange(ctx, docID, minIdx, maxIdx)
	if err != nil {
		return doc.Sections[sectionIndex], currentTokens, nil
	}

	return result, EstimateTokens(result), nil
}

// ============================================================================
// Helpers
// ============================================================================

// Count returns statistics about the RAG index
func (c *RAGServer) Count(ctx context.Context) (chunks int, documents int, err error) {
	logutil.Debug(logSign, "Count: retrieving statistics")
	chunks, err = c.Store.CountChunks(ctx)
	if err != nil {
		return 0, 0, fmt.Errorf("failed to count chunks: %w", err)
	}
	documents, err = c.Store.CountDocuments(ctx)
	if err != nil {
		return 0, 0, fmt.Errorf("failed to count documents: %w", err)
	}
	return chunks, documents, nil
}

// Clear removes all data from the RAG index
func (c *RAGServer) Clear() error {
	logutil.Debug(logSign, "Clear: removing all data")
	if err := c.Store.DeleteAll(); err != nil {
		return fmt.Errorf("failed to clear RAG index: %w", err)
	}
	return nil
}

// DeleteDocument atomically removes a document and all its associated chunks
// from the RAG index. Uses a single database transaction to ensure consistency:
// either both the document and its chunks are deleted, or neither is.
// Returns an error if the document is not found.
func (c *RAGServer) DeleteDocument(ctx context.Context, docID string) error {
	logutil.Debug(logSign, "DeleteDocument: %s", docID)
	if err := c.Store.DeleteDocument(ctx, docID); err != nil {
		logutil.Error(logSign, "orcollm: failed to delete document %s: %v", docID, err)
		return fmt.Errorf("failed to delete document: %w", err)
	}
	logutil.Info(logSign, "orcollm: document deleted: %s", docID)
	return nil
}

// ListTags returns all unique tags from document metadata in the RAG index.
// The tags are extracted from the Metadata JSON column and returned sorted alphabetically.
func (c *RAGServer) ListTags(ctx context.Context) ([]string, error) {
	logutil.Debug(logSign, "ListTags: retrieving all unique tags")
	tags, err := c.Store.ListAllTags(ctx)
	if err != nil {
		return nil, fmt.Errorf("failed to list tags: %w", err)
	}
	return tags, nil
}

// ListDocuments returns all unique tags from document metadata in the RAG index.
// The tags are extracted from the Metadata JSON column and returned sorted alphabetically.
func (c *RAGServer) ListDocuments(ctx context.Context, tags []string) ([]DocumentTitle, error) {
	logutil.Debug(logSign, "ListTags: retrieving all unique tags")
	docs, err := c.Store.ListDocumentTitlesByTags(ctx, tags)
	if err != nil {
		return nil, fmt.Errorf("failed to list docs: %w", err)
	}
	return docs, nil
}

func (c *RAGServer) GetDocument(ctx context.Context, docID string) (*Document, error) {
	return c.Store.GetDocument(ctx, docID)
}

func (c *RAGServer) GetDocumentSection(ctx context.Context, docID string, section int) (*DocumentSection, error) {
	doc, err := c.Store.GetDocument(ctx, docID)
	if err != nil {
		return nil, err
	}

	sections := doc.Sections
	if section < 0 || section >= len(sections) {
		return nil, fmt.Errorf("invalid section index")
	}

	sectionText := sections[section]
	return &DocumentSection{
		DocumentTitle: doc.DocumentTitle,
		Section:       sectionText,
		SectionIdx:    section,
	}, nil
}

// GetConfig returns the current RAG configuration.
func (c *RAGServer) GetConfig() RAGConfig {
	logutil.Debug(logSign, "GetConfig: retrieving current configuration")
	cfg := RAGConfig{
		CosineEnable: c.CosineSimilarity != nil,
		MMREnable:    c.MMRSelector != nil,
	}
	if c.CosineSimilarity != nil {
		cfg.CosineTopK = c.CosineSimilarity.TopK
		cfg.CosineMinP = c.CosineSimilarity.MinP
	}
	if c.MMRSelector != nil {
		cfg.MMRTopK = c.MMRSelector.TopK
		cfg.MMRLambda = c.MMRSelector.Lambda
	}
	return cfg
}

// SetConfig updates the RAG configuration.
// Passing enable=false for cosine or mmr will disable the respective component.
// Safe to call concurrently with AddDocument / Search.
func (c *RAGServer) SetConfig(cfg RAGConfig) {
	logutil.Info(logSign, "SetConfig: cosine_top_k=%d, cosine_min_p=%.2f, mmr_top_k=%d, mmr_lambda=%.2f, cosine_enabled=%v, mmr_enabled=%v",
		cfg.CosineTopK, cfg.CosineMinP, cfg.MMRTopK, cfg.MMRLambda, cfg.CosineEnable, cfg.MMREnable)

	c.mu.Lock()
	defer c.mu.Unlock()

	if cfg.CosineEnable {
		if c.CosineSimilarity == nil {
			c.CosineSimilarity = &CosineSimilarity{}
		}
		c.CosineSimilarity.TopK = cfg.CosineTopK
		c.CosineSimilarity.MinP = cfg.CosineMinP
	} else {
		c.CosineSimilarity = nil
	}

	if cfg.MMREnable {
		if c.MMRSelector == nil {
			c.MMRSelector = &MMRSelector{}
		}
		c.MMRSelector.TopK = cfg.MMRTopK
		c.MMRSelector.Lambda = cfg.MMRLambda
	} else {
		c.MMRSelector = nil
	}
}

// ---------- helper accessors (read-locked) ----------

func (c *RAGServer) getEmbedder() *EmbeddingClient {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.Embedder
}

func (c *RAGServer) getChunker() *Chunker {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.Chunker
}

func (c *RAGServer) getCosineSimilarity() *CosineSimilarity {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.CosineSimilarity
}

func (c *RAGServer) getMMRSelector() *MMRSelector {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.MMRSelector
}

// Close releases all resources held by the RAGServer.
// It closes the SQLite database connection and drains the embedding client's
// HTTP transport to prevent resource leaks.
// Close is idempotent: calling it multiple times is safe.
func (c *RAGServer) Close() error {
	logutil.Debug(logSign, "Close: releasing resources")
	var res closeResult

	c.mu.Lock()
	store := c.Store
	embedder := c.Embedder
	// Zero out to allow idempotent calls
	c.Store = nil
	c.Embedder = nil
	c.mu.Unlock()

	if store != nil {
		if err := store.Close(); err != nil {
			res.Errors = append(res.Errors, fmt.Errorf("store close: %w", err))
		}
	}

	if embedder != nil {
		embedder.Close()
	}

	if len(res.Errors) > 0 {
		return &res
	}
	logutil.Info(logSign, "RAGServer closed")
	return nil
}
