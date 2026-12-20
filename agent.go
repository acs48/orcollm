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

// AgentResponse wraps the Response with additional agent execution metadata
type AgentResponse struct {
	*Response
	ToolCallsMade   int     // Total number of tool calls executed
	Iterations      int     // Number of tool-call rounds before final response
	ExecutionErrors []error // Any errors encountered during tool execution
}

// Agent works exactly as a Conversation with the difference that it automates the call to tools when done
type Agent struct {
	Conversation
	MaxIterations int `formgen:"desc=[iterations on tool];default=[50];isrequired"` // Maximum number of tool-call iterations before aborting
}

// NewAgent creates a new agent with the given model, client, and tool registry
func NewAgent(model string, client *Client) *Agent {
	logutil.Info(logSign, "orcollm: creating new agent (model: %s)", model)

	a := &Agent{
		MaxIterations: 50, // Default safety limit
	}
	a.init(model, client)

	if cw, name, e := client.GetLlamaCppProps(); e == nil {
		a.ContextWindow = cw
		a.Model = name
	} else {
		logutil.Debug(logSign, "orcollm: could not auto-detect context window for agent: %v", e)
	}

	return a
}

func (a *Agent) Clone(keepHistory, keepTools bool) *Agent {
	//c := a.Conversation.Clone(keepHistory, keepTools)
	newA := &Agent{
		Conversation:  *a.Conversation.Clone(keepHistory, keepTools),
		MaxIterations: a.MaxIterations,
	}
	return newA
}

// SetMaxIterations sets the maximum number of tool-call iterations before aborting.
// This prevents infinite loops if the LLM keeps requesting tools without providing a final answer.
func (a *Agent) SetMaxIterations(n int) {
	a.MaxIterations = n
}

// GetMaxIterations returns the current max iterations setting
func (a *Agent) GetMaxIterations() int {
	return a.MaxIterations
}

// SendUserMessage sends a user message and returns the assistant's response.
// If the LLM requests tool calls, they are automatically executed and the results
// are sent back until a final response is obtained or max iterations is reached.
// If callback is nil, the response is non-streaming and returned directly.
// If callback is provided, the response is streamed.
// Returns an AgentResponse with execution metadata.
// A context can optionally be provided. Cancellation, Deadline or Timout of the context will
// interrupt any child operation, i.e. actions with multiple iterations or tool calls.
// Each child operation (llm calls, tool calls, workflows) will also have own intenrnal timeout as spcified
// in the conversation options
func (a *Agent) SendUserMessage(content string, callback StreamCallback, ctx context.Context) (*AgentResponse, error) {
	logutil.Info(logSign, "orcollm: agent SendUserMessage (max_iterations: %d)", a.MaxIterations)

	if ctx == nil {
		ctx = context.Background()
	}

	resp, err := a.Conversation.SendUserMessage(content, callback, ctx)
	if err != nil {
		logutil.Error(logSign, "orcollm: agent SendUserMessage initial call failed: %v", err)
		return nil, err
	}

	agentResp, err := a.toolCallWorker(resp, callback, 0, 0, ctx)
	if err != nil {
		logutil.Error(logSign, "orcollm: agent toolCallWorker failed: %v", err)
	}
	return agentResp, err
}

// SendMultiUserMessage sends a user message with multiple content items (text, images, etc.)
// and returns the assistant's response.
// If callback is nil, the response is non-streaming and returned directly.
// If callback is provided, the response is streamed, the callback is called for each chunk,
// and the accumulated response is also returned.
// A context can optionally be provided. Cancellation, Deadline or Timout of the context will
// interrupt any child operation, i.e. actions with multiple iterations or tool calls.
// Each child operation (llm calls, tool calls, workflows) will also have own intenrnal timeout as spcified
// in the conversation options
func (a *Agent) SendMultiUserMessage(callback StreamCallback, ctx context.Context, items ...ContentItem) (*AgentResponse, error) {
	logutil.Info(logSign, "orcollm: agent SendMultiUserMessage (max_iterations: %d)", a.MaxIterations)

	if ctx == nil {
		ctx = context.Background()
	}

	resp, err := a.Conversation.SendMultiUserMessage(callback, ctx, items...)
	if err != nil {
		logutil.Error(logSign, "orcollm: agent SendMultiUserMessage initial call failed: %v", err)
		return nil, err
	}

	agentResp, err := a.toolCallWorker(resp, callback, 0, 0, ctx)
	if err != nil {
		logutil.Error(logSign, "orcollm: agent toolCallWorker failed: %v", err)
	}
	return agentResp, err
}

// toolCallWorker recursively processes tool calls until a final response is obtained
// or max iterations is reached. iteration tracks the current round (0-indexed).
func (a *Agent) toolCallWorker(resp *Response, callback StreamCallback, iteration int, toolCalls int, ctx context.Context) (*AgentResponse, error) {
	// Safety check: prevent infinite loops
	if iteration >= a.MaxIterations {
		err := fmt.Errorf("max iterations (%d) reached", a.MaxIterations)
		logutil.Error(logSign, "orcollm: agent %v", err)
		return &AgentResponse{
			Response:        resp,
			ToolCallsMade:   toolCalls,
			Iterations:      iteration,
			ExecutionErrors: []error{err},
		}, err
	}

	// Check if LLM wants to call a tool
	if len(resp.Choices) > 0 {
		msg := resp.Choices[0].Message
		if len(msg.ToolCalls) > 0 {

			logutil.Info(logSign, "orcollm: agent iteration %d: %d tool call(s) requested", iteration, len(msg.ToolCalls))

			var executionErrors []error

			// Execute all tools sequentially (batched).
			// Note: Tools run one-by-one in a single goroutine. To make tool execution
			// parallel, the tool owner (caller) must explicitly use goroutines/errgroup
			// before/after SendUserMessage, since parallel tool calls require changes
			// to how results are ordered and merged back into the conversation.
			results := make([]ToolExecutionResult, 0, len(msg.ToolCalls))
			for _, tc := range msg.ToolCalls {

				toolctx := ctx
				if a.ToolsTimeout > 0 {
					toolctx2, toolcancel := context.WithTimeoutCause(ctx, a.ToolsTimeout, fmt.Errorf("tool timeout expired"))
					defer toolcancel()
					toolctx = toolctx2
				}

				toolCalls++
				result, err := a.ToolRegistry.ExecuteToolCall(toolctx, tc)
				if err != nil {
					results = append(results,
						ToolExecutionResult{
							ID:     tc.ID,
							Result: fmt.Sprintf("tool returned error: %s", err.Error()),
						},
					)
					executionErrors = append(executionErrors, fmt.Errorf("tool %s: %w", tc.Function.Name, err))
				} else {
					results = append(results, result)
				}
			}

			// check here size of results vs available tokens; error if tool call too big

			// Send tool results back to LLM
			if len(results) > 0 {
				resp, err := a.Conversation.SendToolMessage(results, callback, ctx)
				if err != nil {
					logutil.Error(logSign, "orcollm: agent SendToolMessage failed (iteration %d): %v", iteration, err)
					return nil, err
				}

				// Recursively process any further tool calls
				return a.toolCallWorker(resp, callback, iteration+1, toolCalls, ctx)
			}
		}
	}

	// Final response obtained (no more tool calls)
	logutil.Info(logSign, "orcollm: agent completed after %d iteration(s)", iteration)
	return &AgentResponse{
		Response:        resp,
		ToolCallsMade:   toolCalls,
		Iterations:      iteration,
		ExecutionErrors: nil,
	}, nil
}
