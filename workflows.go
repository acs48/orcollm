// orcollm - Go LLM orchestration library for OpenAI-compatible APIs.
// Copyright (c) 2026 Carlo Seghi (https://github.com/acs48)
// SPDX-License-Identifier: MIT
// Project: https://github.com/acs48/orcollm
// Licensed under the MIT License; see the LICENSE file for details.

package orcollm

import "context"

// Workflowable is the interface for objects
// which can be part of an llm workflow.
// Implement this interface to create custom workflows.
type Workflowable interface {
	CheckTrigger() bool                             // returns true if the condition to trigger the workflow is met
	Workflow(StreamCallback, context.Context) error // method which implements the workflow itself
	String() string                                 // requires a stringer for pretty print
}

// --- Built-in Workflow Implementations ---
// TokenCounter is a simple workflow that can be used to trigger actions
// based on token count thresholds. It's a building block for more complex workflows.
type TokenCounter struct {
	parent      *Conversation
	Threshold   int
	OnThreshold func() // Callback executed when threshold is reached
	triggered   bool
}

// NewTokenCounter creates a workflow that triggers a callback when
// the conversation's total tokens exceed the given threshold.
func NewTokenCounter(parent *Conversation, threshold int, callback func()) *TokenCounter {
	return &TokenCounter{
		parent:      parent,
		Threshold:   threshold,
		OnThreshold: callback,
	}
}

func (tc *TokenCounter) String() string {
	return "Token counter workflow"
}

func (tc *TokenCounter) CheckTrigger() bool {
	return tc.parent.TotalTokens >= tc.Threshold && !tc.triggered
}

func (tc *TokenCounter) Workflow(callback StreamCallback, ctx context.Context) error {
	if tc.OnThreshold != nil {
		tc.OnThreshold()
	}
	tc.triggered = true
	return nil
}

// Reset allows re-triggering the TokenCounter.
func (tc *TokenCounter) Reset() {
	tc.triggered = false
}
