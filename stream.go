// orcollm - Go LLM orchestration library for OpenAI-compatible APIs.
// Copyright (c) 2026 Carlo Seghi (https://github.com/acs48)
// SPDX-License-Identifier: MIT
// Project: https://github.com/acs48/orcollm
// Licensed under the MIT License; see the LICENSE file for details.

package orcollm

import (
	"fmt"
	"io"
	"os"

	"github.com/acs48/logutil"
)

// FmtStream is a formatting helper for streaming responses.
// It formats and outputs chunks with reasoning, tool calls, and content markers.
type FmtStream struct {
	writer      io.Writer
	isReasoning bool
	isTooling   bool
}

// NewFmtStream creates a new formatted stream callback that outputs to stdout.
// This is a convenience function equivalent to NewWriterStream(os.Stdout).
func NewFmtStream() func(*StreamChunk, *AssistantMessage, error) {
	return NewWriterStream(os.Stdout)
}

// NewWriterStream creates a new formatted stream callback that outputs to the specified writer.
// This allows directing output to files, buffers, or any io.Writer.
//
// Examples:
//
//	// Stream to stdout (default)
//	callback := NewWriterStream(os.Stdout)
//
//	// Stream to a file
//	file, _ := os.Create("output.log")
//	callback := NewWriterStream(file)
//
//	// Stream to a buffer
//	var buf strings.Builder
//	callback := NewWriterStream(&buf)
func NewWriterStream(w io.Writer) func(*StreamChunk, *AssistantMessage, error) {
	fs := &FmtStream{writer: w}

	return func(chunk *StreamChunk, accumulated *AssistantMessage, err error) {
		fs.process(chunk, err)
	}
}

// process handles the chunk formatting and output.
// This is the core logic used by both NewFmtStream and NewWriterStream.
func (fs *FmtStream) process(chunk *StreamChunk, err error) {
	if err != nil {
		logutil.Error(logSign, "orcollm: stream error: %v", err)
		fmt.Fprintf(fs.writer, "\nStream error: %v\n", err)
		return
	}
	if len(chunk.Choices) > 0 {
		delta := chunk.Choices[0].Delta

		// Handle reasoning/thought content
		if delta.Reasoning != "" || delta.Thought != "" {
			if !fs.isReasoning {
				fs.isReasoning = true
				fmt.Fprintf(fs.writer, "\n\n[💭 Reasoning starts...]\n\n")
			}
		} else {
			if fs.isReasoning {
				fs.isReasoning = false
				fmt.Fprintf(fs.writer, "\n\n[💭 Reasoning complete]\n\n")
			}
		}
		if delta.Reasoning != "" {
			fmt.Fprintf(fs.writer, "%s", delta.Reasoning)
		}
		if delta.Thought != "" {
			fmt.Fprintf(fs.writer, "%s", delta.Thought)
		}

		// Handle tool calls
		if len(delta.ToolCalls) > 0 {
			if !fs.isTooling {
				fs.isTooling = true
				fmt.Fprintf(fs.writer, "\n[🔧 Tool Call] ")
			}
			for _, tc := range delta.ToolCalls {
				fmt.Fprintf(fs.writer, "%s%s", tc.Function.Name, tc.Function.Arguments)
			}
		} else {
			fs.isTooling = false
		}

		// Handle content
		content := delta.Content
		if content != "" {
			fmt.Fprintf(fs.writer, "%s", content)
		}
	}
}

// NewFmtStreamWithConfig creates a formatted stream callback with custom formatting options.
// This allows enabling/disabling specific output features.
type StreamConfig struct {
	Writer         io.Writer
	ShowReasoning  bool   // Show reasoning/thought markers
	ShowToolCalls  bool   // Show tool call markers
	ReasoningStart string // Custom marker for reasoning start
	ReasoningEnd   string // Custom marker for reasoning end
	ToolCallMarker string // Custom marker for tool calls
}

// DefaultConfig returns a StreamConfig with default settings for stdout.
func DefaultConfig() StreamConfig {
	return StreamConfig{
		Writer:         os.Stdout,
		ShowReasoning:  true,
		ShowToolCalls:  true,
		ReasoningStart: "\n\n[💭 Reasoning starts...]\n\n",
		ReasoningEnd:   "\n\n[💭 Reasoning complete]\n\n",
		ToolCallMarker: "\n\n[🔧 Tool Call] ",
	}
}

// NewStreamWithConfig creates a formatted stream callback with custom configuration.
func NewStreamWithConfig(config StreamConfig) func(*StreamChunk, error) {
	fs := &fmtStreamConfig{
		writer:         config.Writer,
		showReasoning:  config.ShowReasoning,
		showToolCalls:  config.ShowToolCalls,
		reasoningStart: config.ReasoningStart,
		reasoningEnd:   config.ReasoningEnd,
		toolCallMarker: config.ToolCallMarker,
	}

	return func(chunk *StreamChunk, err error) {
		fs.process(chunk, err)
	}
}

type fmtStreamConfig struct {
	writer         io.Writer
	showReasoning  bool
	showToolCalls  bool
	reasoningStart string
	reasoningEnd   string
	toolCallMarker string
	isReasoning    bool
	isTooling      bool
}

func (fs *fmtStreamConfig) process(chunk *StreamChunk, err error) {
	if err != nil {
		logutil.Error(logSign, "orcollm: stream error (config): %v", err)
		fmt.Fprintf(fs.writer, "\nStream error: %v\n", err)
		return
	}
	if len(chunk.Choices) > 0 {
		delta := chunk.Choices[0].Delta

		// Handle reasoning/thought content
		if (delta.Reasoning != "" || delta.Thought != "") && fs.showReasoning {
			if !fs.isReasoning {
				fs.isReasoning = true
				fmt.Fprintf(fs.writer, "%s", fs.reasoningStart)
			}
		} else {
			if fs.isReasoning {
				fs.isReasoning = false
				fmt.Fprintf(fs.writer, "%s", fs.reasoningEnd)
			}
		}
		if delta.Reasoning != "" {
			fmt.Fprintf(fs.writer, "%s", delta.Reasoning)
		}
		if delta.Thought != "" {
			fmt.Fprintf(fs.writer, "%s", delta.Thought)
		}

		// Handle tool calls
		if len(delta.ToolCalls) > 0 && fs.showToolCalls {
			if !fs.isTooling {
				fs.isTooling = true
				fmt.Fprintf(fs.writer, "%s", fs.toolCallMarker)
			}
			for _, tc := range delta.ToolCalls {
				fmt.Fprintf(fs.writer, "%s%s", tc.Function.Name, tc.Function.Arguments)
			}
		} else {
			fs.isTooling = false
		}

		// Handle content
		content := delta.Content
		if content != "" {
			fmt.Fprintf(fs.writer, "%s", content)
		}
	}
}
