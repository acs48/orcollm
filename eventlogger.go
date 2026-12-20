// orcollm - Go LLM orchestration library for OpenAI-compatible APIs.
// Copyright (c) 2026 Carlo Seghi (https://github.com/acs48)
// SPDX-License-Identifier: MIT
// Project: https://github.com/acs48/orcollm
// Licensed under the MIT License; see the LICENSE file for details.

package orcollm

import (
	"time"
)

// EventType identifies the kind of event
type EventType string

const (
	EventTypeSystemMessage    EventType = "system_message"
	EventTypeUserMessage      EventType = "user_message"
	EventTypeAssistantMessage EventType = "assistant_message"
	EventTypeToolMessage      EventType = "tool_message"
	EventTypeWorkflowStart    EventType = "workflow_start"
	EventTypeWorkflowEnd      EventType = "workflow_end"
	EventTypeTimings          EventType = "timings"
	EventTypeError            EventType = "error"
)

// EventContext carries metadata about an event
type EventContext struct {
	EventType         EventType // Type of event
	WorkflowName      string    // Name of workflow if triggered by workflow (empty for main loop)
	IsWorkflowContext bool      // True if this event is part of a workflow
	Timestamp         time.Time // When the event occurred
	Error             error     // Error if this is an error event
}

// EventCallback is the signature for event callbacks
// Synchronous - will block until callback returns
type EventCallback func(ctx EventContext, data any, history MessageHistory)

// MessageLogger is a workflow that logs/records messages and workflow events.
// Useful for auditing, debugging, or external logging.
//
// New usage: Set OnEvent callback to receive all events
// Legacy usage: Set OnUser, OnAssistant, OnSystem, OnTool, OnWorkflow callbacks
type MessageLogger struct {
	parent *Conversation

	// New unified callback
	OnEvent EventCallback
}

// NewMessageLogger creates a new MessageLogger for the given conversation.
func NewMessageLogger(name string, parent *Conversation) *MessageLogger {
	return &MessageLogger{
		parent: parent,
	}
}

// IsActive returns true if a callback is set, meaning events will actually be fired.
// Used by Conversation to skip expensive DeepCopy() when no logger is listening.
func (ml *MessageLogger) IsActive() bool {
	return ml.OnEvent != nil
}

/*
// CheckTrigger implements Workflowable interface.
// Always returns true - we want to log all messages.

	func (ml *MessageLogger) CheckTrigger() bool {
		return true
	}

// Workflow implements Workflowable interface.
// Logs new messages and workflow history entries.

	func (ml *MessageLogger) Workflow(callback StreamCallback, ctx context.Context) error {
		// If unified callback is set, fire events for all messages
		if ml.OnEvent != nil {
			for _, msg := range ml.parent.Messages {
				var eventType EventType
				switch msg.GetRole() {
				case "user":
					eventType = EventTypeUserMessage
				case "assistant":
					eventType = EventTypeAssistantMessage
				case "system":
					eventType = EventTypeSystemMessage
				case "tool":
					eventType = EventTypeToolMessage
				default:
					continue
				}
				ml.fireEvent(EventContext{
					EventType:         eventType,
					WorkflowName:      "",
					IsWorkflowContext: false,
					Timestamp:         time.Now(),
				}, msg)
			}
		}

		return nil
	}
*/

func (ml *MessageLogger) String() string {
	return "MessageLogger"
}

// fireEvent is a helper to fire events.
// It performs a DeepCopy of history internally so callers can pass the
// original MessageHistory slice without copying. If no callback is set,
// the copy is skipped entirely.
func (ml *MessageLogger) fireEvent(ctx EventContext, data any, history MessageHistory) {
	if ml.OnEvent != nil {
		// Deep copy history so the callback receives an immutable snapshot
		// and cannot mutate the conversation's live message history.
		if history != nil {
			snap, err := history.DeepCopy()
			if err != nil {
				snap = nil
			}
			history = snap
		}
		ml.OnEvent(ctx, data, history)
	}
	// If OnEvent is nil, silently discard — no copy needed.
}

// fireMessageEvent fires a message event
func (ml *MessageLogger) fireMessageEvent(eventType EventType, msg MessageI, history MessageHistory) {
	ctx := EventContext{
		EventType:         eventType,
		WorkflowName:      "",
		IsWorkflowContext: false,
		Timestamp:         time.Now(),
	}
	ml.fireEvent(ctx, msg, history)
}

// fireWorkflowEvent fires a workflow event
func (ml *MessageLogger) fireWorkflowEvent(eventType EventType, workflowName string, history MessageHistory) {
	ctx := EventContext{
		EventType:         eventType,
		WorkflowName:      workflowName,
		IsWorkflowContext: false,
		Timestamp:         time.Now(),
	}
	ml.fireEvent(ctx, nil, history)
}

// fireWorkflowEvent fires a workflow event
func (ml *MessageLogger) fireTimingsEvent(timings *Timings, history MessageHistory) {
	ctx := EventContext{
		EventType:         EventTypeTimings,
		WorkflowName:      "",
		IsWorkflowContext: false,
		Timestamp:         time.Now(),
	}
	ml.fireEvent(ctx, timings, history)
}

// fireErrorEvent fires an error event
func (ml *MessageLogger) fireErrorEvent(e error, histoy MessageHistory) {
	ctx := EventContext{
		EventType:         EventTypeError,
		WorkflowName:      "",
		IsWorkflowContext: false,
		Timestamp:         time.Now(),
		Error:             e,
	}
	ml.fireEvent(ctx, e, histoy)
}
