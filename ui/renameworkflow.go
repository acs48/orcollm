// orcollm - Go LLM orchestration library for OpenAI-compatible APIs.
// Copyright (c) 2026 Carlo Seghi (https://github.com/acs48)
// SPDX-License-Identifier: MIT
// Project: https://github.com/acs48/orcollm
// Licensed under the MIT License; see the LICENSE file for details.

package orcollmui

import (
	"context"
	"fmt"
	"strings"

	"github.com/acs48/logutil"
	"github.com/acs48/orcollm"
)

const logSign = "rename workflow"

// RenameCallback is the signature for the rename suggestion callback.
type RenameCallback func(suggestedName string)

// RenameWorkflow analyzes the conversation and suggests a tab rename.
// Triggers after the first user+assistant exchange, and once thereafter
// when a new assistant message arrives (not mid-stream).
//
// Usage:
//
//	rw := orcollm.NewRenameWorkflow(&agent.Conversation, func(name string) {
//	    tabItem.SetText(name)
//	})
//	agent.AddWorkflow(rw)
type RenameWorkflow struct {
	conversation *orcollm.Conversation
	onRename     RenameCallback
}

// NewRenameWorkflow creates a new rename workflow.
// conversation: typically &agent.Conversation
// onRename: callback invoked with the suggested name (caller-side, e.g., UI update)
func NewRenameWorkflow(conversation *orcollm.Conversation, onRename RenameCallback) *RenameWorkflow {
	return &RenameWorkflow{
		conversation: conversation,
		onRename:     onRename,
	}
}

// String returns the workflow name for Workflowable interface
func (rw *RenameWorkflow) String() string {
	return "RenameWorkflow"
}

// CheckTrigger returns true after a user+assistant exchange:
// - At least 2 messages (user + assistant)
// - Last message is an assistant message
func (rw *RenameWorkflow) CheckTrigger() bool {

	history := rw.conversation.GetMessages()
	if len(history) > 5 {
		return false
	}

	// Last message must be assistant
	if rw.conversation.GetLastMessage().GetRole() != "assistant" {
		return false
	}

	return true
}

// Workflow sends a summarization prompt to the LLM and delivers the result
// to the caller via the onRename callback.
func (rw *RenameWorkflow) Workflow(callback orcollm.StreamCallback, ctx context.Context) error {
	prompt := rw.summarizePrompt()
	logutil.Debug(logSign, "orcollm: RenameWorkflow executing with prompt: %s", prompt)

	// Clone without history and without tools
	tempConv := rw.conversation.Clone(false, false)
	tempConv.SetEnableReasoning(false)

	resp, err := tempConv.SendUserMessage(prompt, callback, ctx)
	if err != nil {
		return fmt.Errorf("RenameWorkflow: LLM call failed: %w", err)
	}

	suggestedName := rw.extractName(resp)
	if suggestedName == "" {
		return fmt.Errorf("RenameWorkflow: could not extract name from LLM response")
	}

	logutil.Info(logSign, "orcollm: RenameWorkflow suggested name: %q", suggestedName)

	if rw.onRename != nil {
		rw.onRename(suggestedName)
	}

	return nil
}

// summarizePrompt builds the LLM prompt for conversation summarization.
func (rw *RenameWorkflow) summarizePrompt() string {
	var sb strings.Builder

	sb.WriteString("You are a conversation naming assistant.\n\n")
	sb.WriteString("Analyze the following conversation and generate a concise name.\n\n")
	sb.WriteString("Rules:\n")
	sb.WriteString("- Return ONLY the name, nothing else\n")
	sb.WriteString("- best 2-3 words, max 4 words\n")
	sb.WriteString("- No quotes, no trailing punctuation, no tabs, no newline, no markdown; just plain text\n")
	sb.WriteString("- Capture the main topic or intent\n\n")
	sb.WriteString("Conversation:\n")

	for _, m := range rw.conversation.GetMessages() {
		role := strings.ToUpper(m.GetRole())
		if role == "SYSTEM" {
			continue
		}
		content := m.GetContentText()
		if content != "" {
			sb.WriteString(fmt.Sprintf("[%s]: %s\n", role, content))
		}
	}

	return sb.String()
}

// extractName parses the LLM response to get the suggested name.
func (rw *RenameWorkflow) extractName(resp *orcollm.Response) string {
	if len(resp.Choices) == 0 {
		return ""
	}

	name := strings.TrimSpace(resp.Choices[0].Message.Content)
	name = strings.Trim(name, "\"'")
	name = strings.TrimRight(name, ".!,;:")
	name = strings.ReplaceAll(name, "\n", " ")

	if len(name) > 80 {
		name = name[:80]
	}

	return name
}
