// orcollm - Go LLM orchestration library for OpenAI-compatible APIs.
// Copyright (c) 2026 Carlo Seghi (https://github.com/acs48)
// SPDX-License-Identifier: MIT
// Project: https://github.com/acs48/orcollm
// Licensed under the MIT License; see the LICENSE file for details.

package rag

import (
	"crypto/sha256"
	"fmt"
	"strings"
	"unicode"

	"github.com/acs48/logutil"
)

// Chunker handles text chunking with configurable size and overlap.
// All size fields are in TOKENS (approximate, via EstimateTokens).
type Chunker struct {
	ChunkSize    int `formgen:"desc=[Chunk size];default=[512];tab=[MMR];tab=[Chunker];isrequired"` // Target tokens per chunk
	Overlap      int `formgen:"desc=[Overlap];default=[50];tab=[MMR];tab=[Chunker];isrequired"`     // Overlap between chunks in tokens
	MinChunkSize int `formgen:"desc=[Minimum chunk size];default=[380];tab=[Chunker];isrequired"`   // Minimum chunk size in tokens
}

// NewChunker creates a new chunker with the specified configuration.
// All values are in tokens.
func NewChunker(chunkSizeTokens, overlapTokens, minChunkSize int) *Chunker {
	logutil.Debug("chunk", "NewChunker: size=%d, overlap=%d, minSize=%d", chunkSizeTokens, overlapTokens, minChunkSize)
	return &Chunker{
		ChunkSize:    chunkSizeTokens,
		Overlap:      overlapTokens,
		MinChunkSize: minChunkSize,
	}
}

func NewDefaultChunker() *Chunker {
	logutil.Debug("chunk", "NewDefaultChunker")
	return &Chunker{
		ChunkSize:    512,
		Overlap:      50,
		MinChunkSize: 380,
	}
}

// Chunk splits text into overlapping chunks.
// Sizes are compared in tokens.
// Note: Token estimation uses a simple character-based formula (len)/4.
// This works reasonably for English but may be inaccurate for non-English languages
// (e.g., Chinese, Japanese, Arabic) or code content. For accurate counts, use
// the actual tokenizer from your LLM provider.
func (c *Chunker) Chunk(text string) []string {
	logutil.Debug("chunk", "Chunk: %d characters", len(text))
	text = strings.TrimSpace(text)
	if len(text) == 0 {
		return nil
	}

	// If text fits in one chunk, return as single chunk
	if len(text)/4 <= c.ChunkSize {
		return []string{text}
	}

	chunkSizeChar := c.ChunkSize * 4
	overlapChar := c.Overlap * 4
	start := 0
	textLen := len(text)

	type chunkBound struct {
		start, end int
	}
	rawChunks := make([]chunkBound, 0)

	// generate chunks of approximate size and overlap with semantic split
	for start < textLen {
		rawChunk := chunkBound{
			start: start,
			end:   minInt(start+chunkSizeChar, textLen),
		}
		if rawChunk.end < textLen {
			bpEnd := c.findBreakPoint(text, rawChunk.start, rawChunk.end)
			if bpEnd > start {
				rawChunk.end = bpEnd
			}
		}
		rawChunks = append(rawChunks, rawChunk)

		if rawChunk.end < textLen {
			nextStart := c.findBreakPoint(text, start, rawChunk.end-overlapChar)
			if nextStart > start {
				start = nextStart
			} else {
				start = rawChunk.end - overlapChar
			}
		} else {
			start = textLen
		}
	}

	finalChunks := make([]chunkBound, 0)

	// merge chunks too small
	mergedChunk := rawChunks[0]
	for i := 1; i < len(rawChunks); i++ {
		if (mergedChunk.end-mergedChunk.start)/4 >= c.MinChunkSize {
			finalChunks = append(finalChunks, mergedChunk)
			mergedChunk = rawChunks[i]
		} else {
			mergedChunk.end = rawChunks[i].end
		}
	}
	finalChunks = append(finalChunks, mergedChunk)

	var chunks []string
	for _, c := range finalChunks {
		chunks = append(chunks, text[c.start:c.end])
	}
	return chunks
}

// ChunkResult represents a chunk with its section metadata.
// Simple: just the chunk content and which section (0-based index) it came from.
type ChunkResult struct {
	Content      string // Chunk text content
	SectionIndex int    // Index of the section this chunk came from (0-based)
}

// ChunkWithSections splits text into chunks while tracking which section each chunk came from.
// The text is expected to have sections separated by "\n\n" (as produced by ExtractHTML).
// Also returns the clean sections array for storage.
// Note: Token estimation uses a simple character-based formula (len+3)/4.
// This works reasonably for English but may be inaccurate for non-English languages
// (e.g., Chinese, Japanese, Arabic) or code content. For accurate counts, use
// the actual tokenizer from your LLM provider.
func (c *Chunker) ChunkWithSections(text string) ([]ChunkResult, []string) {
	logutil.Debug("chunk", "ChunkWithSections: %d characters, %d sections", len(text), len(strings.Split(text, "\n\n")))
	text = strings.TrimSpace(text)
	if len(text) == 0 {
		return nil, nil
	}

	// Split into sections by "\n\n" marker
	sections := strings.Split(text, "\n\n")

	// Clean up sections
	var cleanSections []string
	for _, sec := range sections {
		trimmed := strings.TrimSpace(sec)
		if trimmed != "" {
			cleanSections = append(cleanSections, trimmed)
		}
	}

	if len(cleanSections) == 0 {
		return nil, nil
	}

	// If MinChunkSize is set, merge adjacent small sections before chunking
	if c.MinChunkSize > 0 {
		cleanSections = c.mergeSmallSections(cleanSections)
	}

	// Chunk each section and track which section it came from
	var results []ChunkResult

	for secIdx, secText := range cleanSections {
		// If section fits in one chunk (token comparison)
		if EstimateTokens(secText) <= c.ChunkSize {
			results = append(results, ChunkResult{
				Content:      secText,
				SectionIndex: secIdx,
			})
		} else {
			// Split section into multiple chunks
			chunks := c.Chunk(secText)
			for _, chunkText := range chunks {
				results = append(results, ChunkResult{
					Content:      chunkText,
					SectionIndex: secIdx,
				})
			}
		}
	}

	return results, cleanSections
}

// mergeSmallSections merges adjacent sections that are below the minimum token threshold.
// This prevents tiny, meaningless chunks from being created for small HTML block elements.
func (c *Chunker) mergeSmallSections(sections []string) []string {
	if len(sections) <= 1 {
		return sections
	}

	var merged []string
	var current string

	for i, sec := range sections {

		if i == 0 {
			current = sec
			continue
		}

		currentTokens := EstimateTokens(current)

		// Merge if either the current accumulated text or the next section is too small
		if currentTokens < c.MinChunkSize {
			current += "\n\n" + sec
		} else {
			merged = append(merged, current)
			current = sec
		}
	}

	if current != "" {
		merged = append(merged, current)
	}

	return merged
}

// findBreakPoint finds the best break point within the range
// Returns the position of the break point, or 0 if none found
func (c *Chunker) findBreakPoint(text string, start, end int) int {
	// Try to find sentence boundaries first (. ! ?)
	breakPoints := []rune{'.', '!', '?', '\n'}

	// Search for break points from end towards start
	for i := end - 1; i > start; i-- {
		for _, bp := range breakPoints {
			if i > 0 && rune(text[i]) == bp {
				// Include the break point and any following whitespace
				endPos := i + 1
				for endPos < len(text) && unicode.IsSpace(rune(text[endPos])) {
					endPos++
				}
				return endPos
			}
		}
	}

	// If no sentence boundary found, try word boundary
	for i := end - 1; i > start; i-- {
		if unicode.IsSpace(rune(text[i])) {
			return i + 1
		}
	}

	return 0
}

// GenerateChunkID creates a unique ID for a chunk based on its content and index
func GenerateChunkID(docID string, index int) string {
	content := fmt.Sprintf("%s:%d", docID, index)
	hash := sha256.Sum256([]byte(content))
	return fmt.Sprintf("chunk_%x", hash[:16])
}

// GenerateDocID creates a unique ID for a document based on its content and source
func GenerateDocID(source string, content string) string {
	contentFull := fmt.Sprintf("%s:%s", source, content[:minInt(100, len(content))])
	hash := sha256.Sum256([]byte(contentFull))
	return fmt.Sprintf("doc_%x", hash[:16])
}

// minInt returns the minimum of two integers
func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}
