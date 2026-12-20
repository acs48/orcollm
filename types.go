// orcollm - Go LLM orchestration library for OpenAI-compatible APIs.
// Copyright (c) 2026 Carlo Seghi (https://github.com/acs48)
// SPDX-License-Identifier: MIT
// Project: https://github.com/acs48/orcollm
// Licensed under the MIT License; see the LICENSE file for details.

package orcollm

import (
	"encoding/json"
	"fmt"
	"strings"
)

// ToolFunctionParameter represents a single parameter in a tool function
type ToolFunctionParameter struct {
	Type        string         `json:"type"`
	Description string         `json:"description,omitempty"`
	Enum        []string       `json:"enum,omitempty"`
	Properties  map[string]any `json:"properties,omitempty"`
	Required    []string       `json:"required,omitempty"`
}

// ToolFunction represents a tool function definition
type ToolFunction struct {
	Name        string                `json:"name"`
	Description string                `json:"description,omitempty"`
	Parameters  ToolFunctionParameter `json:"parameters"`
}

// Tool represents a tool that can be used by the LLM
type Tool struct {
	Type     string       `json:"type"`
	Function ToolFunction `json:"function"`
}

// ToolCall represents a tool call request from the LLM
type ToolCall struct {
	ID       string           `json:"id"`
	Type     string           `json:"type"`
	Function ToolCallFunction `json:"function"`
}

// ToolCallFunction represents the function part of a tool call
type ToolCallFunction struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

// String returns a pretty-printed representation of the tool call function.
// Format: functionname(arg1: value1, arg2: value2)
func (tc *ToolCallFunction) String() string {
	if tc.Name == "" {
		return ""
	}

	// Parse arguments JSON into a map
	var args map[string]interface{}
	if err := json.Unmarshal([]byte(tc.Arguments), &args); err != nil {
		// If parsing fails, return raw arguments
		return fmt.Sprintf("%s(%s)", tc.Name, tc.Arguments)
	}

	// Build formatted argument list
	var argParts []string
	for k, v := range args {
		argParts = append(argParts, fmt.Sprintf("%s: %v", k, v))
	}

	// Sort arguments for consistent output (optional, but nicer)
	// Simple join - for full sorting would need to track order
	return fmt.Sprintf("%s(%s)", tc.Name, strings.Join(argParts, ", "))
}

// String returns a pretty-printed representation of the tool call.
// Format: functionname(arg1: value1, arg2: value2)
func (tc *ToolCall) String() string {
	return tc.Function.String()
}

// Choice represents a choice in the response
type Choice struct {
	Index        int               `json:"index"`
	Message      *AssistantMessage `json:"message,omitempty"`
	FinishReason string            `json:"finish_reason,omitempty"`
	Delta        *AssistantMessage `json:"delta,omitempty"`
}

// Usage represents token usage statistics
type Usage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
}

// Response represents the LLM response
type Response struct {
	ID      string   `json:"id"`
	Model   string   `json:"model"`
	Choices []Choice `json:"choices"`
	Usage   *Usage   `json:"usage,omitempty"`
	Timings *Timings `json:"timings,omitempty"`
}

// Timings represents timing information from llama.cpp WebUI responses.
// Contains performance metrics for prompt processing and token generation.
type Timings struct {
	CacheN              int     `json:"cache_n"`                // Number of tokens in cache
	PromptN             int     `json:"prompt_n"`               // Number of prompt tokens
	PromptMS            float64 `json:"prompt_ms"`              // Total prompt processing time (ms)
	PromptPerTokenMS    float64 `json:"prompt_per_token_ms"`    // Average time per prompt token (ms)
	PromptPerSecond     float64 `json:"prompt_per_second"`      // Prompt tokens per second
	PredictedN          int     `json:"predicted_n"`            // Number of generated tokens
	PredictedMS         float64 `json:"predicted_ms"`           // Total generation time (ms)
	PredictedPerTokenMS float64 `json:"predicted_per_token_ms"` // Average time per generated token (ms)
	PredictedPerSecond  float64 `json:"predicted_per_second"`   // Generated tokens per second
}

// StreamChunk represents a streaming response chunk
type StreamChunk struct {
	ID                string   `json:"id"`
	Model             string   `json:"model"`
	Choices           []Choice `json:"choices"`
	Created           int64    `json:"created,omitempty"`
	Object            string   `json:"object,omitempty"`
	SystemFingerprint string   `json:"system_fingerprint,omitempty"`
	Usage             *Usage   `json:"usage,omitempty"`   // Token usage (typically in final chunk)
	Timings           *Timings `json:"timings,omitempty"` // Timing info (llama.cpp WebUI specific)
}

// Dump prints the raw JSON representation of the response for debugging.
// This is useful to inspect the actual JSON received from the server.
func (r *Response) Dump() {
	if b, err := json.MarshalIndent(r, "", "  "); err == nil {
		fmt.Println(string(b))
	} else {
		fmt.Printf("Error marshaling response: %v\n", err)
	}
}

// DumpRaw prints the raw JSON bytes received from the server.
// This bypasses unmarshaling to show exactly what the server sent.
func DumpRaw(jsonBytes []byte) {
	var raw map[string]interface{}
	if err := json.Unmarshal(jsonBytes, &raw); err == nil {
		if pretty, err := json.MarshalIndent(raw, "", "  "); err == nil {
			fmt.Println(string(pretty))
		} else {
			fmt.Println(string(jsonBytes))
		}
	} else {
		fmt.Println(string(jsonBytes))
	}
}

// DumpChunk prints the raw JSON representation of a stream chunk for debugging.
// Use this to inspect what the server actually sends in each chunk.
func (s *StreamChunk) DumpChunk() {
	if b, err := json.MarshalIndent(s, "", "  "); err == nil {
		fmt.Println("=== StreamChunk ===")
		fmt.Println(string(b))
		fmt.Println("===================")
	} else {
		fmt.Printf("Error marshaling chunk: %v\n", err)
	}
}

// DumpChunkRaw prints raw JSON bytes of a stream chunk.
func DumpChunkRaw(jsonBytes []byte) {
	var raw map[string]interface{}
	if err := json.Unmarshal(jsonBytes, &raw); err == nil {
		if pretty, err := json.MarshalIndent(raw, "", "  "); err == nil {
			fmt.Println("=== Raw StreamChunk JSON ===")
			fmt.Println(string(pretty))
			fmt.Println("============================")
		} else {
			fmt.Println(string(jsonBytes))
		}
	} else {
		fmt.Println(string(jsonBytes))
	}
}
