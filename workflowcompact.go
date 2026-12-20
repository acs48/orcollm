// orcollm - Go LLM orchestration library for OpenAI-compatible APIs.
// Copyright (c) 2026 Carlo Seghi (https://github.com/acs48)
// SPDX-License-Identifier: MIT
// Project: https://github.com/acs48/orcollm
// Licensed under the MIT License; see the LICENSE file for details.

package orcollm

import (
	"context"
	"fmt"

	"github.com/acs48/logutil"
)

// CompactHistory automatically summarizes the conversation history
// when token usage approaches the context window limit.
// It replaces the message history (except the system message and the most recent
// user message) with a compact summary, preventing context overflow.
type CompactHistory struct {
	parent               *Conversation
	ActivationThreshold  float64 // Ratio of TotalTokens/ContextWindow that triggers summarization (0.0-1.0)
	SummarySystemMessage string  // System prompt for the summarization sub-conversation
	force                bool    // When true, forces trigger on next CheckTrigger() call
	PostProcess          func()  // Optional callback executed after successful compact
}

// NewCompactHistory creates a new CompactHistory workflow.
// parent is the conversation to monitor and compress.
// threshold is the ratio of TotalTokens/ContextWindow at which summarization triggers (e.g., 0.75 = trigger at 75% full).
// postProcess is an optional callback executed after successful compact (e.g., to reset related workflows).
func NewCompactHistory(parent *Conversation, threshold float64, postProcess func()) *CompactHistory {
	return &CompactHistory{
		parent:              parent,
		ActivationThreshold: threshold,
		SummarySystemMessage: "You are a conversation summarizer. Provide a clear, comprehensive summary of the conversation. " +
			"Include key decisions, important facts, and the current state of discussion. " +
			"Do NOT add commentary or respond to the user - only summarize.",
		PostProcess: postProcess,
	}
}

func (ch *CompactHistory) String() string {
	return "History compact workflow"
}

// CheckTrigger returns true when the parent conversation's token usage
// exceeds the activation threshold relative to its context window,
// or when the force flag is set.
func (ch *CompactHistory) CheckTrigger() bool {
	if ch.force {
		return true
	}
	if ch.parent.ContextWindow <= 0 {
		return false
	}
	if ch.parent.GetLastMessage().GetRole() != "user" {
		return false
	}
	if float64(ch.parent.TotalTokens)/float64(ch.parent.ContextWindow) >= ch.ActivationThreshold {
		return true
	}
	return false
}

// ForceCompact sets the force flag so that CheckTrigger() returns true
// on the next call, causing the workflow to execute at the next workflow
// check (e.g., before/after an LLM call). This integrates with the normal
// trigger flow rather than executing immediately.
func (ch *CompactHistory) ForceCompact() {
	ch.force = true
}

// Workflow executes the summarization.
// It summarizes the conversation history (excluding system and last user message),
// then rebuilds the history as:
//
//	[system] + [summary + lastUserMsg]
//
// All messages are deleted.
func (ch *CompactHistory) Workflow(callback StreamCallback, ctx context.Context) error {
	logutil.Info(logSign, "orcollm: CompactHistory workflow started (messages: %d, tokens: %d/%d)", len(ch.parent.Messages), ch.parent.TotalTokens, ch.parent.ContextWindow)

	if ctx == nil {
		ctx = context.Background()
	}

	msgs := ch.parent.GetMessages()
	if len(msgs) < 3 {
		err := fmt.Errorf("conversation history too short (%d messages) - cannot condense", len(msgs))
		logutil.Warn(logSign, "orcollm: %v", err)
		return err
	}

	// Find system message index (if any)
	systemIdx := -1
	if msgs[0].GetRole() == "system" {
		systemIdx = 0
	}

	// Find first user message index
	firstUserIdx := -1
	for i := systemIdx + 1; i < len(msgs); i++ {
		if msgs[i].GetRole() == "user" {
			firstUserIdx = i
			break
		}
	}
	if firstUserIdx < 0 {
		err := fmt.Errorf("no user message found in conversation history")
		logutil.Error(logSign, "orcollm: %v", err)
		return err
	}

	// Find last user message (must be the most recent message)
	lastUserIdx := len(msgs) - 1
	if msgs[lastUserIdx].GetRole() != "user" {
		logutil.Debug(logSign, "orcollm: last message is not user message, skipping compact (PostProcess still runs)")
		return nil // nothing to summarize, will summarize at next user message (PostProcess still runs)
	}

	// If first and last user message are the same, nothing to condense
	if lastUserIdx == firstUserIdx {
		err := fmt.Errorf("not enough history to compact - only one user message in conversation (need at least a user/assistant pair to summarize)")
		logutil.Warn(logSign, "orcollm: %v", err)
		return err
	}

	lastUserMsg := msgs[lastUserIdx]

	// Build history to summarize: everything from firstUserIdx to lastUserIdx (exclusive)
	historyMsgs := msgs[firstUserIdx:lastUserIdx]
	logutil.Debug(logSign, "orcollm: summarizing %d messages (indices %d to %d)", len(historyMsgs), firstUserIdx, lastUserIdx)

	// Create a sub-conversation for summarization
	subConv := ch.parent.Clone(true, false)
	subConv.SetEnableReasoning(false) // try go for instruct model on summarization!

	// let's try without changing the system prompt
	/*
		if err := subConv.SetSystemMessage(ch.SummarySystemMessage); err != nil {
			logutil.Error(logSign, "orcollm: failed to set system message for summary sub-conversation: %v", err)
			return fmt.Errorf("failed to set summary system message: %w", err)
		}
		for _, m := range historyMsgs {
			subConv.Messages = append(subConv.Messages, m)
		}
	*/

	resp, err := subConv.SendUserMessage("Please summarize the conversation concisely but completely. Do not output any extra comment. Do not use any tool. Just write a concise but complete summary of the conversation", callback, ctx)
	if err != nil {
		logutil.Error(logSign, "orcollm: failed to generate summary: %v", err)
		return fmt.Errorf("failed to generate summary: %w", err)
	}

	if len(resp.Choices) == 0 || resp.Choices[0].Message.GetContentText() == "" {
		err := fmt.Errorf("summary generation returned empty content")
		logutil.Error(logSign, "orcollm: %v", err)
		return err
	}

	// Rebuild: [system] + [summary + lastUserMsg]
	newMessages := make([]MessageI, 0, 2)
	if systemIdx >= 0 {
		newMessages = append(newMessages, msgs[systemIdx])
	}
	ch.parent.Logger.fireMessageEvent(EventTypeSystemMessage, msgs[systemIdx], nil)

	summary := NewTextContent("[Auto generated previous conversation summary: " + resp.Choices[0].Message.GetContentText() + "]")
	newUserMsg := NewUserMessage(lastUserMsg.GetContent()...)
	newUserMsg.AppendContent(summary)

	newMessages = append(newMessages, newUserMsg)
	ch.parent.Logger.fireMessageEvent(EventTypeUserMessage, newUserMsg, nil)

	ch.parent.Messages = newMessages

	// Reset token count since we've compressed the history significantly.
	// Without this, CheckTrigger would still see the old high token count
	// and re-trigger immediately on the next workflow check.
	ch.parent.TotalTokens = 0
	ch.parent.promptTokens = 0
	ch.parent.completionTokens = 0

	// Reset force and trigger post-processing only if compact effectively happened
	ch.force = false
	if ch.PostProcess != nil {
		ch.PostProcess()
	}

	logutil.Info(logSign, "orcollm: CompactHistory completed successfully (messages reduced to %d)", len(newMessages))
	return nil
}
