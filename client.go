// orcollm - Go LLM orchestration library for OpenAI-compatible APIs.
// Copyright (c) 2026 Carlo Seghi (https://github.com/acs48)
// SPDX-License-Identifier: MIT
// Project: https://github.com/acs48/orcollm
// Licensed under the MIT License; see the LICENSE file for details.

package orcollm

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"sync"
	"time"

	"github.com/acs48/logutil"
)

const logSign = "orcollm"

// Client is the LLM API HTTP client - handles only HTTP communication
type Client struct {
	mu         sync.RWMutex
	Name       string `formgen:"desc=[Provider Name];default=[My Provider];size=[10];isrequired;"`
	BaseURL    string `formgen:"desc=[Base URL];default=[http://127.0.0.1:8080];isrequired"`
	ApiKey     string `formgen:"desc=[API Key];default=[your_api_key];password"`
	httpClient *http.Client
}

func (c *Client) Init(baseURL string, apiKey string, timeout time.Duration, maxIdleConns int, idleConnTimeout time.Duration) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.BaseURL = baseURL
	c.ApiKey = apiKey
	c.httpClient = &http.Client{
		Timeout: timeout,
		Transport: &http.Transport{
			MaxIdleConns:        maxIdleConns,
			MaxIdleConnsPerHost: maxIdleConns,
			IdleConnTimeout:     idleConnTimeout,
		},
	}
}

func NewEmptyClient() *Client {
	return &Client{}
}

// TestCall verifies the provider connection by calling the /v1/models endpoint.
// The context allows cancellation from the UI. Returns nil on successful connection.
func (c *Client) TestCall(ctx context.Context) error {
	c.mu.RLock()
	baseURL := c.BaseURL
	apiKey := c.ApiKey
	httpClient := c.httpClient
	c.mu.RUnlock()

	url := baseURL + "/v1/models"
	req, err := http.NewRequestWithContext(ctx, "GET", url, nil)
	if err != nil {
		return fmt.Errorf("failed to create test request: %w", err)
	}

	req.Header.Set("Content-Type", "application/json")
	if apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+apiKey)
	}

	resp, err := httpClient.Do(req)
	if err != nil {
		if ctx.Err() != nil {
			return fmt.Errorf("test call cancelled")
		}
		return fmt.Errorf("test call failed: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		return fmt.Errorf("test call failed with status %d: %s", resp.StatusCode, string(body))
	}

	logutil.Info(logSign, "orcollm: test call successful for provider %s", c.Name)
	return nil
}

// NewClient creates a new HTTP client for LLM API
func NewClient(baseURL string, apiKey string) *Client {
	c := NewEmptyClient()
	c.Init(baseURL, apiKey, 5*time.Minute, 10, 90*time.Second)
	return c
}

// NewClientWithParameters creates a new HTTP client for LLM API
func NewClientWithParameters(baseURL string, apiKey string, timeout time.Duration, maxIdleConns int, idleConnTimeout time.Duration) *Client {
	c := NewEmptyClient()
	c.Init(baseURL, apiKey, timeout, maxIdleConns, idleConnTimeout)
	return c
}

// getConfig returns a snapshot of the client configuration for use in request methods.
// This avoids holding the lock during the HTTP request.
func (c *Client) getConfig() (baseURL string, apiKey string, httpClient *http.Client) {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.BaseURL, c.ApiKey, c.httpClient
}

// StreamOptions provides options for streaming responses
type StreamOptions struct {
	IncludeUsage bool `json:"include_usage"` // If true (default), include usage in the final chunk
}

// SendRequest represents a chat completion request.
// Numeric tuning parameters use pointers so that nil means "omit from JSON (let server use default)"
// while a pointer to a value (including zero) means "explicitly send this value".
type SendRequest struct {
	Model             string        `json:"model"`
	Messages          []MessageI    `json:"messages"`
	Temperature       *float64      `json:"temperature,omitempty"`
	TopP              *float64      `json:"top_p,omitempty"`
	TopK              *int          `json:"top_k,omitempty"`
	MinP              *float64      `json:"min_p,omitempty"`
	MaxTokens         *int          `json:"max_tokens,omitempty"`
	PresencePenalty   *float64      `json:"presence_penalty,omitempty"`
	FrequencyPenalty  *float64      `json:"frequency_penalty,omitempty"`
	RepetitionPenalty *float64      `json:"repeat_penalty,omitempty"`
	Stop              []string      `json:"stop,omitempty"`
	Seed              *int64        `json:"seed,omitempty"`
	Tools             []Tool        `json:"tools,omitempty"`
	ToolChoice        any           `json:"tool_choice,omitempty"`
	Stream            bool          `json:"stream,omitempty"`
	StreamOptions     StreamOptions `json:"stream_options,omitempty"` // Enable usage in streaming

	// --- Additional llama.cpp and openai sampling / tuning parameters ---
	TopNSigma       *float64         `json:"top_n_sigma,omitempty"`
	TypicalP        *float64         `json:"typical_p,omitempty"`
	RepeatLastN     *int             `json:"repeat_last_n,omitempty"`
	IgnoreEOS       *bool            `json:"ignore_eos,omitempty"`
	NKeep           *int             `json:"n_keep,omitempty"`
	NDiscard        *int             `json:"n_discard,omitempty"`
	Grammar         *string          `json:"grammar,omitempty"`
	LogitBias       []LogitBiasEntry `json:"logit_bias,omitempty"`
	Mirostat        *int             `json:"mirostat,omitempty"`
	MirostatTau     *float64         `json:"mirostat_tau,omitempty"`
	MirostatEta     *float64         `json:"mirostat_eta,omitempty"`
	ReasoningEffort *string          `json:"reasoning_effort,omitempty"`

	// --- llama.cpp WebUI specific parameters ---
	ReturnProgress  *bool  `json:"return_progress,omitempty"`
	TimingsPerToken *bool  `json:"timings_per_token,omitempty"`
	ReasoningFormat string `json:"reasoning_format,omitempty"`
	BackendSampling *bool  `json:"backend_sampling,omitempty"`

	// ChatTemplateKwargs contains provider-specific chat template options
	// (e.g., enable_thinking, preserve_thinking for Qwen models).
	ChatTemplateKwargs map[string]any `json:"chat_template_kwargs,omitempty"`
}

// LogitBiasEntry represents a single entry in the logit_bias array.
type LogitBiasEntry struct {
	ID   int     `json:"id"`
	Bias float64 `json:"bias"`
}

// Send sends a request and returns the response
func (c *Client) Send(ctx context.Context, request SendRequest) (*Response, error) {
	baseURL, apiKey, httpClient := c.getConfig()
	url := baseURL + "/v1/chat/completions"
	logutil.Debug(logSign, "orcollm: sending non-streaming request to %s (model: %s, messages: %d)", url, request.Model, len(request.Messages))

	if request.Stream {
		return nil, fmt.Errorf("streaming not supported in Send, use SendStream instead")
	}

	data, err := json.Marshal(request)
	if err != nil {
		logutil.Error(logSign, "orcollm: failed to marshal request: %v", err)
		return nil, fmt.Errorf("failed to marshal request: %w", err)
	}

	req, err := http.NewRequestWithContext(ctx, "POST", url, bytes.NewReader(data))
	if err != nil {
		logutil.Error(logSign, "orcollm: failed to create request: %v", err)
		return nil, fmt.Errorf("failed to create request: %w", err)
	}

	req.Header.Set("Content-Type", "application/json")
	if apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+apiKey)
	}

	resp, err := httpClient.Do(req)
	if err != nil {
		logutil.Error(logSign, "orcollm: HTTP request failed: %v", err)
		return nil, fmt.Errorf("failed to send request: %w", err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		logutil.Error(logSign, "orcollm: failed to read response body: %v", err)
		return nil, fmt.Errorf("failed to read response: %w", err)
	}

	if resp.StatusCode != http.StatusOK {
		logutil.Error(logSign, "orcollm: non-OK status %d: %s", resp.StatusCode, string(body))
		return nil, fmt.Errorf("unexpected status code %d: %s", resp.StatusCode, string(body))
	}

	var response Response
	if err := json.Unmarshal(body, &response); err != nil {
		logutil.Error(logSign, "orcollm: failed to unmarshal response: %v", err)
		fmt.Println(string(body))
		return nil, fmt.Errorf("failed to unmarshal response: %w", err)
	}

	logutil.Info(logSign, "orcollm: non-streaming response received (status: %d)", resp.StatusCode)
	return &response, nil
}

// StreamCallback is a callback function for streaming responses
type internalStreamCallback func(chunk *StreamChunk, err error)
type StreamCallback func(chunk *StreamChunk, accumulated *AssistantMessage, err error)

// EnableStreamUsage enables the usage field in streaming responses.
// This is enabled by default; this method is provided for API consistency.
// This sets stream_options: {include_usage: true} which some servers (including newer llama.cpp) support.
func (r *SendRequest) EnableStreamUsage() {
	r.StreamOptions = StreamOptions{IncludeUsage: true}
}

// DisableStreamUsage disables the usage field in streaming responses.
// Use this only if your server doesn't support stream_options or you want to reduce response size.
func (r *SendRequest) DisableStreamUsage() {
	r.StreamOptions = StreamOptions{IncludeUsage: false}
}

// SendStream sends a request and streams the response
// Returns the accumulated Response with usage after streaming completes.
func (c *Client) sendStream(ctx context.Context, request SendRequest, callback internalStreamCallback) error {
	baseURL, apiKey, httpClient := c.getConfig()
	url := baseURL + "/v1/chat/completions"
	logutil.Debug(logSign, "orcollm: sending streaming request to %s (model: %s, messages: %d)", url, request.Model, len(request.Messages))

	request.Stream = true

	data, err := json.Marshal(request)
	if err != nil {
		logutil.Error(logSign, "orcollm: failed to marshal streaming request: %v", err)
		return fmt.Errorf("failed to marshal request: %w", err)
	}

	req, err := http.NewRequestWithContext(ctx, "POST", url, bytes.NewReader(data))
	if err != nil {
		logutil.Error(logSign, "orcollm: failed to create streaming request: %v", err)
		return fmt.Errorf("failed to create request: %w", err)
	}

	req.Header.Set("Content-Type", "application/json")
	if apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+apiKey)
	}

	resp, err := httpClient.Do(req)
	if err != nil {
		logutil.Error(logSign, "orcollm: streaming HTTP request failed: %v", err)
		return fmt.Errorf("failed to send request: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		logutil.Error(logSign, "orcollm: streaming non-OK status %d: %s", resp.StatusCode, string(body))
		return fmt.Errorf("unexpected status code %d: %s", resp.StatusCode, string(body))
	}

	// Watchdog: translate context cancellation into a response body close.
	// On the WASM (js) build the Fetch API transport only honors the request
	// context while awaiting response headers; once headers arrive the body is
	// streamed through a JS ReadableStream whose Read() ignores the context, so
	// a cancelled context would otherwise leave the scanner blocked indefinitely.
	// Closing resp.Body cancels the ReadableStream and unblocks the pending read.
	stopWatchdog := make(chan struct{})
	go func() {
		select {
		case <-ctx.Done():
			resp.Body.Close()
		case <-stopWatchdog:
		}
	}()
	defer close(stopWatchdog)

	// Use 1MB buffer to handle long LLM responses (especially large tool call arguments)
	scanner := bufio.NewScanner(resp.Body)
	scanner.Buffer(make([]byte, 1024*1024), 1024*1024)
	for scanner.Scan() {
		line := scanner.Text()

		// Skip empty lines
		if len(line) == 0 {
			continue
		}

		// Parse SSE data prefix
		if len(line) > 5 && line[:5] == "data:" {
			line = line[5:]
			// Trim leading space
			if len(line) > 0 && line[0] == ' ' {
				line = line[1:]
			}
		}

		// Skip [DONE] marker
		if line == "[DONE]" {
			break
		}

		var chunk StreamChunk
		if err := json.Unmarshal([]byte(line), &chunk); err != nil {
			logutil.Debug(logSign, "orcollm: skipping unparseable stream chunk: %v", err)
			// Skip unparseable chunks
			continue
		}

		// Call callback with the chunk
		callback(&chunk, nil)
	}

	if err := scanner.Err(); err != nil {
		logutil.Error(logSign, "orcollm: stream reading error: %v", err)
		return fmt.Errorf("error reading stream: %w", err)
	}

	logutil.Info(logSign, "orcollm: streaming response completed (status: %d)", resp.StatusCode)
	return nil
}

// SetHTTPClient sets the HTTP client
func (c *Client) SetHTTPClient(client *http.Client) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.httpClient = client
}

// LlamaCppContextLengthResponse represents the response from llama.cpp /props endpoint
type LlamaCppContextLengthResponse struct {
	NCtx int `json:"n_ctx"`
}

// DumpRawResponse prints the raw JSON response for debugging.
// Use this to inspect what the server actually returns.
func DumpRawResponse(jsonBytes []byte) {
	var raw map[string]interface{}
	if err := json.Unmarshal(jsonBytes, &raw); err == nil {
		if pretty, err := json.MarshalIndent(raw, "", "  "); err == nil {
			fmt.Println("=== Raw Response JSON ===")
			fmt.Println(string(pretty))
			fmt.Println("========================")
		} else {
			fmt.Println(string(jsonBytes))
		}
	} else {
		fmt.Println(string(jsonBytes))
	}
}

// GetLlamaCppProps fetches the context window size from a llama.cpp server.
// This is llama.cpp-specific; other providers will have their own methods.
// Returns the context window size (n_ctx) or an error if the server doesn't support it.
func (c *Client) GetLlamaCppProps() (int, string, error) {
	baseURL, _, httpClient := c.getConfig()
	resp, err := httpClient.Get(baseURL + "/props")
	if err != nil {
		logutil.Debug(logSign, "orcollm: failed to fetch server props: %v", err)
		return 0, "", fmt.Errorf("failed to fetch server props: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		logutil.Debug(logSign, "orcollm: /props endpoint returned status %d", resp.StatusCode)
		return 0, "", fmt.Errorf("unexpected status code %d from /props endpoint", resp.StatusCode)
	}

	var props map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&props); err != nil {
		logutil.Debug(logSign, "orcollm: failed to decode props response: %v", err)
		return 0, "", fmt.Errorf("failed to decode props response: %w", err)
	}

	cwr := 0
	name := ""

	if intr, ok := props["default_generation_settings"]; ok {
		if intv, ok := intr.(map[string]any); ok {
			if cwa, ok := intv["n_ctx"]; ok {
				if cwi, ok := cwa.(float64); ok {
					logutil.Info(logSign, "orcollm: context window size: %d", int(cwi))
					cwr = int(cwi)
				}
			}
		}
	}

	if intr, ok := props["model_alias"]; ok {
		if nmi, ok := intr.(string); ok {
			logutil.Info(logSign, "orcollm: model name: %s", nmi)
			name = nmi
		}
	}

	errStr := ""
	if cwr == 0 {
		errStr = "cannot get props from baseurl; enter context window manually"
	}
	if name == "" {
		errStr += "; cannot get props from baseurl; enter context window manually"
	}

	if errStr != "" {
		logutil.Debug(logSign, "orcollm: ")
		return cwr, name, fmt.Errorf("cannot get props from baseurl; enter context window manually")
	}

	return cwr, name, nil

}
