// orcollm - Go LLM orchestration library for OpenAI-compatible APIs.
// Copyright (c) 2026 Carlo Seghi (https://github.com/acs48)
// SPDX-License-Identifier: MIT
// Project: https://github.com/acs48/orcollm
// Licensed under the MIT License; see the LICENSE file for details.

package orcollm

import (
	"fmt"
	"strings"
	"sync"
)

type MessageHistory []MessageI

func (mi MessageHistory) DeepCopy() (MessageHistory, error) {
	// Deep-copy the message slice using type-specific DeepCopy methods
	snap := make([]MessageI, len(mi))
	for i, m := range mi {
		if m == nil {
			snap[i] = nil
			continue
		}
		// Use the DeepCopy() method on each message type
		switch typed := m.(type) {
		case *SystemMessage:
			snap[i] = typed.DeepCopy()
		case *UserMessage:
			snap[i] = typed.DeepCopy()
		case *AssistantMessage:
			snap[i] = typed.DeepCopy()
		case *ToolMessage:
			snap[i] = typed.DeepCopy()
		default:
			return nil, fmt.Errorf("cannot make deep copy of message type %T", m)
		}
	}
	return snap, nil
}

// ContentType represents the type of content item
type ContentType string

const (
	ContentTypeText     ContentType = "text"
	ContentTypeImageURL ContentType = "image_url"
)

// ImageURL represents an image URL for multimodal input
type ImageURL struct {
	URL    string `json:"url"`
	Detail string `json:"detail,omitempty"` // "auto", "low", "high"
}

// ContentItem represents a single item in a content array
type ContentItem struct {
	Type     ContentType `json:"type"`
	Text     string      `json:"text,omitempty"`
	ImageURL *ImageURL   `json:"image_url,omitempty"`
}

func NewTextContent(text string) ContentItem {
	return ContentItem{
		Type: ContentTypeText,
		Text: text,
	}
}

// DeepCopy creates a deep copy of the ContentItem
func (c *ContentItem) DeepCopy() ContentItem {
	if c.ImageURL != nil {
		imageURL := &ImageURL{
			URL:    c.ImageURL.URL,
			Detail: c.ImageURL.Detail,
		}
		return ContentItem{
			Type:     c.Type,
			Text:     c.Text,
			ImageURL: imageURL,
		}
	}
	return ContentItem{
		Type:     c.Type,
		Text:     c.Text,
		ImageURL: nil,
	}
}

// MessageI is the interface for all message types
type MessageI interface {
	GetRole() string
	GetContent() []ContentItem
	GetContentText() string // Convenience: returns first text content or concatenation
	GetReasoning() string   // Single reasoning field (covers both reasoning/thought)
	GetToolCalls() []ToolCall
	GetToolCallID() string
	SetContent(content []ContentItem) error // Replace content (returns error for immutable messages)
	AppendContent(item ContentItem) error   // Append content item (returns error for immutable messages)
	AppendText(text string) error           // Convenience: append text content (returns error for immutable messages)
	String() string                         // pretty print support
	DeepCopy() MessageI                     // Creates a deep copy of the message
}

// SystemMessage represents a system message with simple string content
type SystemMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// NewSystemMessage creates a new system message
func NewSystemMessage(content string) *SystemMessage {
	return &SystemMessage{
		Role:    "system",
		Content: content,
	}
}

// GetRole returns the role of the message
func (m *SystemMessage) GetRole() string {
	return "system"
}

// GetContent returns the content as a slice of ContentItem
func (m *SystemMessage) GetContent() []ContentItem {
	return []ContentItem{{Type: ContentTypeText, Text: m.Content}}
}

// GetContentText returns the text content
func (m *SystemMessage) GetContentText() string {
	return m.Content
}

// GetReasoning returns reasoning (system messages don't have reasoning)
func (m *SystemMessage) GetReasoning() string {
	return ""
}

// GetToolCalls returns tool calls (system messages don't have tool calls)
func (m *SystemMessage) GetToolCalls() []ToolCall {
	return nil
}

// GetToolCallID returns the tool call ID (system messages don't have tool calls)
func (m *SystemMessage) GetToolCallID() string {
	return ""
}

// SetContent replaces content (not supported for system messages)
func (m *SystemMessage) SetContent(content []ContentItem) error {
	return fmt.Errorf("SetContent not supported for system messages")
}

// AppendContent appends content item (not supported for system messages)
func (m *SystemMessage) AppendContent(item ContentItem) error {
	return fmt.Errorf("AppendContent not supported for system messages")
}

// AppendText appends text content (not supported for system messages)
func (m *SystemMessage) AppendText(text string) error {
	return fmt.Errorf("AppendText not supported for system messages")
}

func (m *SystemMessage) String() string {
	return m.Content
}

// DeepCopy creates a deep copy of the SystemMessage
func (m *SystemMessage) DeepCopy() MessageI {
	return &SystemMessage{
		Role:    m.Role,
		Content: m.Content,
	}
}

// UserMessage represents a user message with array content for multimodal support
type UserMessage struct {
	Role    string        `json:"role"`
	Content []ContentItem `json:"content"`
}

// NewUserMessageMulti creates a new user message with multiple content items
func NewUserMessage(items ...ContentItem) *UserMessage {
	return &UserMessage{
		Role:    "user",
		Content: items,
	}
}

// GetRole returns the role of the message
func (m *UserMessage) GetRole() string {
	return "user"
}

// GetContent returns the content
func (m *UserMessage) GetContent() []ContentItem {
	return m.Content
}

// GetContentText concatenates all text content items
func (m *UserMessage) GetContentText() string {
	var text string
	for _, item := range m.Content {
		if item.Type == ContentTypeText {
			text += item.Text + "\n\n"
		}
	}
	return text
}

// GetReasoning returns reasoning (user messages don't have reasoning)
func (m *UserMessage) GetReasoning() string {
	return ""
}

// GetToolCalls returns tool calls (user messages don't have tool calls)
func (m *UserMessage) GetToolCalls() []ToolCall {
	return nil
}

// GetToolCallID returns the tool call ID (user messages don't have tool calls)
func (m *UserMessage) GetToolCallID() string {
	return ""
}

// SetContent replaces content
func (m *UserMessage) SetContent(content []ContentItem) error {
	m.Content = content
	return nil
}

// AppendContent appends content item
func (m *UserMessage) AppendContent(item ContentItem) error {
	m.Content = append(m.Content, item)
	return nil
}

// AppendText appends text content
func (m *UserMessage) AppendText(text string) error {
	m.Content = append(m.Content, NewTextContent(text))
	return nil
}

func (m *UserMessage) String() string {
	var sb strings.Builder
	for _, chunk := range m.Content {
		sb.WriteString(chunk.Text)
		sb.WriteByte('\n')
	}
	return sb.String()
}

// DeepCopy creates a deep copy of the UserMessage
func (m *UserMessage) DeepCopy() MessageI {
	content := make([]ContentItem, len(m.Content))
	for i, item := range m.Content {
		content[i] = item.DeepCopy()
	}
	return &UserMessage{
		Role:    m.Role,
		Content: content,
	}
}

// AssistantMessage represents an assistant message with array content and reasoning
type AssistantMessage struct {
	Role      string     `json:"role"`
	Content   string     `json:"content"` // note! assistant never sends array of content!
	Reasoning string     `json:"reasoning_content,omitempty"`
	Thought   string     `json:"thought,omitempty"` // Alternative field name for reasoning
	ToolCalls []ToolCall `json:"tool_calls,omitempty"`

	// Internal storage for llm generation performance if available
	Timings *Timings `json:"-"`

	// Internal streaming accumulators (not JSON serialized)
	contentBuilder   strings.Builder
	reasoningBuilder strings.Builder
	thoughtBuilder   strings.Builder
	toolCallMap      map[string]int              // ID -> index in ToolCalls slice
	toolCallArgs     map[string]*strings.Builder // ID -> arguments builder for each tool call

	// Mutex for thread-safe access during streaming (writer goroutine vs. UI poller goroutine)
	mu             sync.RWMutex
	StreamComplete chan struct{} `json:"-"`
}

// AssistantMessageSnapshot is an immutable, thread-safe point-in-time copy
// of an AssistantMessage's accumulated content. Safe to read from any goroutine.
type AssistantMessageSnapshot struct {
	Content   string
	Reasoning string
	Thought   string
	ToolCalls []ToolCall

	Timings Timings
}

func (m *AssistantMessage) StreamBuilder(chunk *StreamChunk, err error) {
	if err != nil {
		return
	}
	if chunk == nil || len(chunk.Choices) == 0 {
		return
	}

	delta := chunk.Choices[0].Delta

	m.mu.Lock()
	defer m.mu.Unlock()

	// Append text content to builders
	if delta.Reasoning != "" {
		m.reasoningBuilder.WriteString(delta.Reasoning)
	}
	if delta.Thought != "" {
		m.thoughtBuilder.WriteString(delta.Thought)
	}
	if delta.Content != "" {
		m.contentBuilder.WriteString(delta.Content)
	}

	// Process tool calls with resilient field merging
	if len(delta.ToolCalls) > 0 {
		for _, tc := range delta.ToolCalls {
			if tc.ID == "" {
				// No ID: continuation of the last tool call - merge all fields
				if len(m.ToolCalls) > 0 {
					idx := len(m.ToolCalls) - 1
					lastTC := &m.ToolCalls[idx]
					if tc.Type != "" && lastTC.Type == "" {
						lastTC.Type = tc.Type
					}
					if tc.Function.Name != "" && lastTC.Function.Name == "" {
						lastTC.Function.Name = tc.Function.Name
					}
					if builder, ok := m.toolCallArgs[lastTC.ID]; ok {
						builder.WriteString(tc.Function.Arguments)
						lastTC.Function.Arguments = builder.String()
					}
				}
			} else if existing, ok := m.toolCallMap[tc.ID]; ok {
				// Known ID: merge fields and append arguments
				existingTC := &m.ToolCalls[existing]
				if tc.Type != "" && existingTC.Type == "" {
					existingTC.Type = tc.Type
				}
				if tc.Function.Name != "" && existingTC.Function.Name == "" {
					existingTC.Function.Name = tc.Function.Name
				}
				if builder, ok := m.toolCallArgs[tc.ID]; ok {
					builder.WriteString(tc.Function.Arguments)
					existingTC.Function.Arguments = builder.String()
				}
			} else {
				// New ID: register tool call with all fields
				m.toolCallMap[tc.ID] = len(m.ToolCalls)
				m.ToolCalls = append(m.ToolCalls, tc)
				argBuilder := &strings.Builder{}
				argBuilder.WriteString(tc.Function.Arguments)
				m.toolCallArgs[tc.ID] = argBuilder
				// Set arguments to initial value
				m.ToolCalls[len(m.ToolCalls)-1].Function.Arguments = tc.Function.Arguments
			}
		}
	}

	// Update public fields with current accumulated content (live assignment)
	//m.Content = m.contentBuilder.String()
	//m.Reasoning = m.reasoningBuilder.String()
	//m.Thought = m.thoughtBuilder.String()
}

func (m *AssistantMessage) CloseBuilder() {
	// Update public fields with current accumulated content (live assignment)
	close(m.StreamComplete) // signal streaming is complete
	m.Content = m.contentBuilder.String()
	m.Reasoning = m.reasoningBuilder.String()
	m.Thought = m.thoughtBuilder.String()
}

func (m *AssistantMessage) IsStreaming() bool {
	select {
	case <-m.StreamComplete:
		return false
	default:
		return true
	}
}

// NewAssistantMessage creates a new assistant message with text content
func NewAssistantMessage() *AssistantMessage {
	return &AssistantMessage{
		Role:         "assistant",
		toolCallMap:  make(map[string]int),
		toolCallArgs: make(map[string]*strings.Builder),

		StreamComplete: make(chan struct{}),
	}
}

// Snapshot returns a thread-safe point-in-time copy of the current accumulated state.
// The returned snapshot is safe to read without holding any lock.
// ToolCalls are deep-copied to avoid races with the writer goroutine.
func (m *AssistantMessage) Snapshot() AssistantMessageSnapshot {
	m.mu.RLock()
	defer m.mu.RUnlock()

	toolCalls := make([]ToolCall, len(m.ToolCalls))
	for i, tc := range m.ToolCalls {
		toolCalls[i] = ToolCall{
			ID:   tc.ID,
			Type: tc.Type,
			Function: ToolCallFunction{
				Name:      tc.Function.Name,
				Arguments: tc.Function.Arguments,
			},
		}
	}

	newTimings := Timings{}
	if m.Timings != nil {
		newTimings = *m.Timings
	}

	if m.IsStreaming() {
		return AssistantMessageSnapshot{
			Content:   m.contentBuilder.String(),
			Reasoning: m.reasoningBuilder.String(),
			Thought:   m.thoughtBuilder.String(),
			ToolCalls: toolCalls,

			Timings: newTimings,
		}
	} else {
		return AssistantMessageSnapshot{
			Content:   m.Content,
			Reasoning: m.Reasoning,
			Thought:   m.Thought,
			ToolCalls: toolCalls,

			Timings: newTimings,
		}
	}
}

// GetRole returns the role of the message
func (m *AssistantMessage) GetRole() string {
	return "assistant"
}

// GetContent returns the content
func (m *AssistantMessage) GetContent() []ContentItem {
	return []ContentItem{NewTextContent(m.Content)}
}

// GetContentText concatenates all text content items
func (m *AssistantMessage) GetContentText() string {
	return m.Content
}

// GetReasoning returns reasoning content
func (m *AssistantMessage) GetReasoning() string {
	return m.Reasoning
}

// GetToolCalls returns tool calls
func (m *AssistantMessage) GetToolCalls() []ToolCall {
	return m.ToolCalls
}

// GetToolCallID returns the tool call ID (assistant messages don't have tool call ID)
func (m *AssistantMessage) GetToolCallID() string {
	return ""
}

// SetContent replaces content
func (m *AssistantMessage) SetContent(content []ContentItem) error {
	if len(content) != 1 {
		return fmt.Errorf("cannot set assistant with more than 1 item")
	}
	m.Content = content[0].Text
	return nil
}

// AppendContent appends content item
func (m *AssistantMessage) AppendContent(item ContentItem) error {
	if m.Content == "" {
		m.Content = item.Text
	} else {
		m.Content += "\n" + item.Text
	}
	return nil
}

// AppendText appends text content
func (m *AssistantMessage) AppendText(text string) error {
	m.Content += text
	return nil
}

func (m *AssistantMessage) String() string {
	return m.Content
}

// DeepCopy creates a deep copy of the AssistantMessage.
// Note: Internal streaming accumulators (builders, maps) are not copied as they are transient.
func (m *AssistantMessage) DeepCopy() MessageI {
	toolCalls := make([]ToolCall, len(m.ToolCalls))
	for i, tc := range m.ToolCalls {
		toolCalls[i] = ToolCall{
			ID:   tc.ID,
			Type: tc.Type,
			Function: ToolCallFunction{
				Name:      tc.Function.Name,
				Arguments: tc.Function.Arguments,
			},
		}
	}
	rv := &AssistantMessage{
		Role:      m.Role,
		Content:   m.Content,
		Reasoning: m.Reasoning,
		Thought:   m.Thought,
		ToolCalls: toolCalls,
		// Builders and maps are transient - not copied
		StreamComplete: make(chan struct{}),
	}

	newTimings := Timings{}
	if m.Timings != nil {
		newTimings = *m.Timings
	}
	rv.Timings = &newTimings

	close(rv.StreamComplete) // an assistantmessage clone cannot be streaming
	return rv
}

// ToolMessage represents a tool message with simple string content
type ToolMessage struct {
	Role       string `json:"role"`
	Content    string `json:"content"`
	ToolCallID string `json:"tool_call_id"`
}

// NewToolMessage creates a new tool message
func NewToolMessage(toolCallID, content string) *ToolMessage {
	return &ToolMessage{
		Role:       "tool",
		Content:    content,
		ToolCallID: toolCallID,
	}
}

// GetRole returns the role of the message
func (m *ToolMessage) GetRole() string {
	return "tool"
}

// GetContent returns the content as a slice of ContentItem
func (m *ToolMessage) GetContent() []ContentItem {
	return []ContentItem{{Type: ContentTypeText, Text: m.Content}}
}

// GetContentText returns the text content
func (m *ToolMessage) GetContentText() string {
	return m.Content
}

// GetReasoning returns reasoning (tool messages don't have reasoning)
func (m *ToolMessage) GetReasoning() string {
	return ""
}

// GetToolCalls returns tool calls (tool messages don't have tool calls)
func (m *ToolMessage) GetToolCalls() []ToolCall {
	return nil
}

// GetToolCallID returns the tool call ID
func (m *ToolMessage) GetToolCallID() string {
	return m.ToolCallID
}

// SetContent replaces content (not supported for tool messages)
func (m *ToolMessage) SetContent(content []ContentItem) error {
	return fmt.Errorf("SetContent not supported for tool messages")
}

// AppendContent appends content item (not supported for tool messages)
func (m *ToolMessage) AppendContent(item ContentItem) error {
	return fmt.Errorf("AppendContent not supported for tool messages")
}

// AppendText appends text content (not supported for tool messages)
func (m *ToolMessage) AppendText(text string) error {
	return fmt.Errorf("AppendText not supported for tool messages")
}

func (m *ToolMessage) String() string {
	return m.Content
}

// DeepCopy creates a deep copy of the ToolMessage
func (m *ToolMessage) DeepCopy() MessageI {
	return &ToolMessage{
		Role:       m.Role,
		Content:    m.Content,
		ToolCallID: m.ToolCallID,
	}
}
