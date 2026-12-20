// orcollm - Go LLM orchestration library for OpenAI-compatible APIs.
// Copyright (c) 2026 Carlo Seghi (https://github.com/acs48)
// SPDX-License-Identifier: MIT
// Project: https://github.com/acs48/orcollm
// Licensed under the MIT License; see the LICENSE file for details.

package rag

import (
	"context"
)

type Raggable interface {
	Search(ctx context.Context, query string, tags []string, maxTokens int) (*SearchResults, error)
	SearchAsTool(ctx context.Context, query string, tags []string, maxTokens int) (map[string]any, error)

	AddDocumentFromContent(ctx context.Context, source string, data []byte, metadata *DocMetadata) error

	GetDocument(ctx context.Context, docID string) (*Document, error)
	GetDocumentSection(ctx context.Context, docID string, sectionID int) (*DocumentSection, error)
	ListDocuments(ctx context.Context, tags []string) ([]DocumentTitle, error)

	DeleteDocument(ctx context.Context, docID string) error

	Count(ctx context.Context) (chunks int, documents int, err error)
	ListTags(ctx context.Context) ([]string, error)
}
