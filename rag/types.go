// orcollm - Go LLM orchestration library for OpenAI-compatible APIs.
// Copyright (c) 2026 Carlo Seghi (https://github.com/acs48)
// SPDX-License-Identifier: MIT
// Project: https://github.com/acs48/orcollm
// Licensed under the MIT License; see the LICENSE file for details.

package rag

import (
	"encoding/json"
	"strings"
)

// DocMetadata is the structured metadata for a document.
// Use json.Marshal/Unmarshal to serialize it for storage.
type DocMetadata struct {
	Author  string   `json:"author,omitempty"`
	Date    string   `json:"date,omitempty"`
	Version string   `json:"version,omitempty"`
	Tags    []string `json:"tags,omitempty"` // Multiple tags per document
}

// MarshalJSONBytes returns the metadata as a JSON byte slice, or "{}" if nil.
func (m *DocMetadata) MarshalJSONBytes() []byte {
	if m == nil {
		return []byte("{}")
	}
	b, err := json.Marshal(m)
	if err != nil {
		return []byte("{}")
	}
	return b
}

// UnmarshalMetadata parses a JSON byte slice into *DocMetadata.
func UnmarshalMetadata(data []byte) *DocMetadata {
	var m DocMetadata
	if len(data) == 0 || string(data) == "{}" || string(data) == "null" {
		return &m
	}
	if err := json.Unmarshal(data, &m); err != nil {
		return &m
	}
	return &m
}

// ContainsTag returns true if any of the given tags appear in the metadata tags.
func (m *DocMetadata) ContainsTag(tags ...string) bool {
	if m == nil || len(m.Tags) == 0 {
		return false
	}
	for _, t := range tags {
		for _, mt := range m.Tags {
			if strings.EqualFold(t, mt) {
				return true
			}
		}
	}
	return false
}

// DocumentTitle holds a document's ID, source title, and tags from metadata.
type DocumentTitle struct {
	ID       string       `json:"doc_id"`
	Source   string       `json:"source"`
	Metadata *DocMetadata `json:"metadata"` // Structured metadata (author, date, version, tags)
}

type DocumentSection struct {
	DocumentTitle
	Section    string `json:"section"`
	SectionIdx int    `json:"section_index"`
}

// Document represents a source document in the RAG system
type Document struct {
	DocumentTitle

	Content  string   `json:"full_content"` // Full document text
	Sections []string `json:"sections"`     // Sections array (for HTML docs, each element is a block section)
}

// Chunk represents a text chunk extracted from a document
type Chunk struct {
	ID           string       `json:"id"`            // Unique chunk identifier
	Content      string       `json:"content"`       // Chunk text content
	Embedding    []float32    `json:"-"`             // Vector embedding
	Metadata     *DocMetadata `json:"metadata"`      // Structured metadata inherited from parent document
	Source       string       `json:"source"`        // Original document source
	DocID        string       `json:"document_id"`   // Parent document ID
	Index        int          `json:"chunk_index"`   // Chunk index within document
	SectionIndex int          `json:"section_index"` // Index into document.Sections array (for context retrieval)
}

// SearchResult represents a single search result with similarity score.
// Chunk is a pointer to avoid copying the entire Chunk struct (including
// the embedding vector) when building or iterating over result sets.
type SearchResult struct {
	Chunk      *Chunk  `json:"chunk"`
	Similarity float32 `json:"similarity"`
	Rank       int     `json:"rank"` // Final 1-based rank
}

// SearchResults contains the results of a similarity search
type SearchResults struct {
	Query      string          `json:"query"`       // Original query text
	Results    []*SearchResult `json:"results"`     // Sorted results (highest similarity first)
	TotalFound int             `json:"num_results"` // Total chunks searched
}

type CosineSimilarity struct {
	Enabled bool    `formgen:"desc=[Enable cosine similarity search];default=[true];tab=[Similarity]"`
	TopK    int     `formgen:"desc=[Max number of results];default=[20];tab=[Similarity];isrequired"`
	MinP    float32 `formgen:"desc=[Similarity min threshold];default=[0.3];tab=[Similarity];isrequired"`
}

func NewCosineSimilarity(topK int, minP float32) *CosineSimilarity {
	return &CosineSimilarity{
		TopK: topK,
		MinP: minP,
	}
}

func DefaultCosineSimilarity() *CosineSimilarity {
	return &CosineSimilarity{
		Enabled: true,
		TopK:    20,
		MinP:    0.3,
	}
}

func EmptyCosineSimilarity() *CosineSimilarity {
	return &CosineSimilarity{
		Enabled: false,
		TopK:    20,
		MinP:    0.3,
	}
}

type MMRSelector struct {
	Enabled bool    `formgen:"desc=[Enable MMR selector];default=[true];tab=[MMR]"`
	TopK    int     `formgen:"desc=[Max number of results];default=[10];tab=[MMR];isrequired"`
	Lambda  float32 `formgen:"desc=[Results diversity threshold];default=[0.7];tab=[MMR];isrequired"`
}

func NewMMRSelector(topK int, lambda float32) *MMRSelector {
	return &MMRSelector{
		Enabled: true,
		TopK:    topK,
		Lambda:  lambda,
	}
}

func EmptyMMRSelector() *MMRSelector {
	return &MMRSelector{
		Enabled: false,
		TopK:    10,
		Lambda:  0.7,
	}
}

func DefaultMMRSelector() *MMRSelector {
	return &MMRSelector{
		Enabled: true,
		TopK:    10,
		Lambda:  0.7,
	}
}

// RAGConfig holds the configurable search parameters for a RAGServer.
// Zero values are valid (e.g., CosineTopK=0 means "use default").
type RAGConfig struct {
	CosineEnable bool    `json:"cosine_enabled" formgen:"desc=[Enable cosine similarity search];tab=[Cosine]"`              // Whether cosine similarity search is enabled
	CosineTopK   int     `json:"cosine_top_k" formgen:"desc=[Max candidate chunks from cosine search];tab=[Cosine]"`        // Max candidate chunks from cosine search
	CosineMinP   float32 `json:"cosine_min_p" formgen:"desc=[Minimum cosine similarity threshold];tab=[Cosine]"`            // Minimum cosine similarity threshold
	MMREnable    bool    `json:"mmr_enabled" formgen:"desc=[Enable MMR diversification];tab=[MMR]"`                         // Whether MMR diversification is enabled
	MMRTopK      int     `json:"mmr_top_k" formgen:"desc=[Final result count after MMR diversification];tab=[MMR]"`         // Final result count after MMR diversification
	MMRLambda    float32 `json:"mmr_lambda" formgen:"desc=[MMR lambda (1.0=pure relevance, 0.0=pure diversity)];tab=[MMR]"` // MMR lambda (1.0=pure relevance, 0.0=pure diversity)
}
