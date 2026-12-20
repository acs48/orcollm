// orcollm - Go LLM orchestration library for OpenAI-compatible APIs.
// Copyright (c) 2026 Carlo Seghi (https://github.com/acs48)
// SPDX-License-Identifier: MIT
// Project: https://github.com/acs48/orcollm
// Licensed under the MIT License; see the LICENSE file for details.

package rag

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"time"

	"github.com/acs48/logutil"
)

// EmbeddingClient handles communication with llama.cpp embedding endpoint
type EmbeddingClient struct {
	BaseURL    string        `formgen:"desc=[BaseURL];default=[http://127.0.0.1:8088];tab=[Provider];isrequired"`
	APIKey     string        `formgen:"desc=[API Key];default=[your_api_key];tab=[Provider];password"` // Optional API key for authentication (Bearer token)
	Model      string        `formgen:"desc=[Model];default=[nomic-embed];tab=[Provider];isrequired"`
	Timeout    time.Duration `formgen:"desc=[timeout for requests];default=[5m];tab=[Provider];isrequired"`
	httpClient *http.Client
}

// NewEmbeddingClientWithTimeout creates a new embedding client with custom timeout.
// API key is optional - pass empty string if not needed.
func NewEmbeddingClientWithTimeout(baseURL string, model string, apiKey string, timeout time.Duration) *EmbeddingClient {
	e := &EmbeddingClient{
		BaseURL: baseURL,
		APIKey:  apiKey,
		Model:   model,
		Timeout: timeout,
	}
	e.Init()
	return e
}

// NewEmptyEmbeddingClient creates a void embedding client which needs to be initialized via Init
// used for ui access where config is set up at runtime
func NewEmptyEmbeddingClient() *EmbeddingClient {
	return &EmbeddingClient{}
}

func (e *EmbeddingClient) Init() {
	e.httpClient = &http.Client{
		Timeout: e.Timeout,
	}
}

// EmbeddingRequest represents the request to the embeddings endpoint.
// Input accepts a single string (serialized as string by json.Marshal).
type EmbeddingRequest struct {
	Model  string `json:"model"`
	Input  string `json:"input"`
	Encode string `json:"encoding_format,omitempty"` // "float" or "base64"
}

// EmbeddingBatchRequest represents a batch request to the embeddings endpoint.
// The OpenAI-compatible API accepts an array of strings as input and returns
// one embedding per element, preserving order via the Index field in the response.
type EmbeddingBatchRequest struct {
	Model  string   `json:"model"`
	Input  []string `json:"input"`
	Encode string   `json:"encoding_format,omitempty"` // "float" or "base64"
}

// EmbeddingResponse represents the response from the embeddings endpoint
type EmbeddingResponse struct {
	Object string          `json:"object"`
	Data   []EmbeddingData `json:"data"`
	Model  string          `json:"model"`
	Usage  EmbeddingUsage  `json:"usage"`
}

// EmbeddingData represents a single embedding in the response
type EmbeddingData struct {
	Object    string    `json:"object"`
	Embedding []float32 `json:"embedding"`
	Index     int       `json:"index"`
}

// EmbeddingUsage represents token usage in the response
type EmbeddingUsage struct {
	PromptTokens int `json:"prompt_tokens"`
	TotalTokens  int `json:"total_tokens"`
}

// Embed generates an embedding vector for the given text.
// The context can be used to cancel the request or enforce a deadline.
func (e *EmbeddingClient) Embed(ctx context.Context, text string) ([]float32, error) {
	logutil.Debug(logSign, "orcollm: embedding request to %s (model: %s, text len: %d)", e.BaseURL, e.Model, len(text))

	req := EmbeddingRequest{
		Model: e.Model,
		Input: text,
	}

	data, err := json.Marshal(req)
	if err != nil {
		logutil.Error(logSign, "orcollm: failed to marshal embedding request: %v", err)
		return nil, fmt.Errorf("failed to marshal request: %w", err)
	}

	httpReq, err := http.NewRequestWithContext(ctx, "POST", e.BaseURL+"/v1/embeddings", bytes.NewReader(data))
	if err != nil {
		logutil.Error(logSign, "orcollm: failed to create embedding request: %v", err)
		return nil, fmt.Errorf("failed to create request: %w", err)
	}

	httpReq.Header.Set("Content-Type", "application/json")

	// Add Authorization header if API key is provided
	if e.APIKey != "" {
		httpReq.Header.Set("Authorization", "Bearer "+e.APIKey)
	}

	resp, err := e.httpClient.Do(httpReq)
	if err != nil {
		logutil.Error(logSign, "orcollm: embedding HTTP request failed: %v", err)
		return nil, fmt.Errorf("failed to send request: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		err := fmt.Errorf("unexpected status code %d: %s", resp.StatusCode, string(body))
		logutil.Error(logSign, "orcollm: embedding API error: %v", err)
		return nil, err
	}

	var embeddingResp EmbeddingResponse
	if err := json.NewDecoder(resp.Body).Decode(&embeddingResp); err != nil {
		logutil.Error(logSign, "orcollm: failed to decode embedding response: %v", err)
		return nil, fmt.Errorf("failed to decode response: %w", err)
	}

	if len(embeddingResp.Data) == 0 {
		err := fmt.Errorf("no embeddings returned")
		logutil.Warn(logSign, "orcollm: %v", err)
		return nil, err
	}

	logutil.Debug(logSign, "orcollm: embedding generated (dim: %d)", len(embeddingResp.Data[0].Embedding))
	return embeddingResp.Data[0].Embedding, nil
}

// EmbedBatch generates embeddings for multiple texts in a single API call.
// The OpenAI-compatible embeddings API accepts an array as the "input" field
// and returns one embedding per element in the response Data array, indexed
// by the Index field to preserve order.
// The context can be used to cancel the request or enforce a deadline.
func (e *EmbeddingClient) EmbedBatch(ctx context.Context, texts []string) ([][]float32, error) {
	if len(texts) == 0 {
		return nil, fmt.Errorf("empty texts slice")
	}

	logutil.Debug(logSign, "orcollm: batch embedding request to %s (model: %s, count: %d)", e.BaseURL, e.Model, len(texts))

	req := EmbeddingBatchRequest{
		Model: e.Model,
		Input: texts,
	}

	data, err := json.Marshal(req)
	if err != nil {
		logutil.Error(logSign, "orcollm: failed to marshal batch embedding request: %v", err)
		return nil, fmt.Errorf("failed to marshal request: %w", err)
	}

	httpReq, err := http.NewRequestWithContext(ctx, "POST", e.BaseURL+"/v1/embeddings", bytes.NewReader(data))
	if err != nil {
		logutil.Error(logSign, "orcollm: failed to create batch embedding request: %v", err)
		return nil, fmt.Errorf("failed to create request: %w", err)
	}

	httpReq.Header.Set("Content-Type", "application/json")

	// Add Authorization header if API key is provided
	if e.APIKey != "" {
		httpReq.Header.Set("Authorization", "Bearer "+e.APIKey)
	}

	resp, err := e.httpClient.Do(httpReq)
	if err != nil {
		logutil.Error(logSign, "orcollm: batch embedding HTTP request failed: %v", err)
		return nil, fmt.Errorf("failed to send request: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		err := fmt.Errorf("unexpected status code %d: %s", resp.StatusCode, string(body))
		logutil.Error(logSign, "orcollm: batch embedding API error: %v", err)
		return nil, err
	}

	var embeddingResp EmbeddingResponse
	if err := json.NewDecoder(resp.Body).Decode(&embeddingResp); err != nil {
		logutil.Error(logSign, "orcollm: failed to decode batch embedding response: %v", err)
		return nil, fmt.Errorf("failed to decode response: %w", err)
	}

	if len(embeddingResp.Data) != len(texts) {
		err := fmt.Errorf("expected %d embeddings but got %d", len(texts), len(embeddingResp.Data))
		logutil.Error(logSign, "orcollm: %v", err)
		return nil, err
	}

	// Build result map by index to handle out-of-order responses
	embByIndex := make(map[int][]float32, len(embeddingResp.Data))
	for _, d := range embeddingResp.Data {
		embByIndex[d.Index] = d.Embedding
	}

	// Extract in original order
	embeddings := make([][]float32, len(texts))
	for i := range texts {
		emb, ok := embByIndex[i]
		if !ok {
			err := fmt.Errorf("missing embedding for index %d", i)
			logutil.Error(logSign, "orcollm: %v", err)
			return nil, err
		}
		embeddings[i] = emb
	}

	logutil.Debug(logSign, "orcollm: batch embedding generated (%d texts, dim: %d)", len(embeddings), len(embeddings[0]))
	return embeddings, nil
}

// GetDimensions returns the embedding dimension by embedding a test string.
// Uses a background context since this is an internal probe call.
func (e *EmbeddingClient) GetDimensions() (int, error) {
	logutil.Info(logSign, "orcollm: probing embedding dimensions from %s", e.BaseURL)
	emb, err := e.Embed(context.Background(), "test")
	if err != nil {
		logutil.Error(logSign, "orcollm: failed to probe embedding dimensions: %v", err)
		return 0, err
	}
	logutil.Info(logSign, "orcollm: embedding dimensions: %d", len(emb))
	return len(emb), nil
}

// Close drains the underlying HTTP transport to release idle connections.
// Calling Close prevents connection/resource leaks when the EmbeddingClient
// is no longer needed. Close is idempotent.
func (e *EmbeddingClient) Close() {
	if e.httpClient != nil && e.httpClient.Transport != nil {
		if t, ok := e.httpClient.Transport.(*http.Transport); ok {
			t.CloseIdleConnections()
		}
	}
}
