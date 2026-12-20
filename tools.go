// orcollm - Go LLM orchestration library for OpenAI-compatible APIs.
// Copyright (c) 2026 Carlo Seghi (https://github.com/acs48)
// SPDX-License-Identifier: MIT
// Project: https://github.com/acs48/orcollm
// Licensed under the MIT License; see the LICENSE file for details.

package orcollm

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/acs48/logutil"
)

// ToolHandler is a function that handles tool execution with context support
type ToolHandler func(ctx context.Context, args map[string]any) (any, error)

// ToolRegistry manages tool definitions and their handlers
type ToolRegistry struct {
	tools   map[string]ToolHandler
	defs    []Tool
	enabled map[string]bool // tracks enabled state per tool name (default: true)
}

// NewToolRegistry creates a new tool registry
func NewToolRegistry() *ToolRegistry {
	return &ToolRegistry{
		tools:   make(map[string]ToolHandler),
		defs:    []Tool{},
		enabled: make(map[string]bool),
	}
}

// AddTool registers a tool with its handler. Tool is enabled by default.
func (tr *ToolRegistry) AddTool(name string, handler ToolHandler, description string, params map[string]any) *ToolRegistry {
	tr.tools[name] = handler
	tr.enabled[name] = true // enabled by default

	// Build tool definition
	paramStruct := ToolFunctionParameter{
		Type:       "object",
		Properties: params,
	}

	// Extract required parameters
	var required []string
	for k, v := range params {
		if m, ok := v.(map[string]any); ok {
			if reqa, ok := m["required"]; ok {
				if reqb, ok := reqa.(bool); ok {
					if reqb {
						required = append(required, k)
					}
				}
			}
		}
	}
	paramStruct.Required = required

	def := Tool{
		Type: "function",
		Function: ToolFunction{
			Name:        name,
			Description: description,
			Parameters:  paramStruct,
		},
	}

	tr.defs = append(tr.defs, def)
	return tr
}

// RegisterWithBuilder registers a tool built with ToolBuilder. Tool is enabled by default.
func (tr *ToolRegistry) RegisterWithBuilder(tool Tool, handler ToolHandler) *ToolRegistry {
	tr.tools[tool.Function.Name] = handler
	tr.enabled[tool.Function.Name] = true // enabled by default
	tr.defs = append(tr.defs, tool)
	return tr
}

// GetTools returns only the enabled tool definitions for LLM.
// Disabled tools are filtered out so the LLM will not attempt to call them.
func (tr *ToolRegistry) GetTools() []Tool {
	if tr.defs == nil {
		return []Tool{}
	}
	var filtered []Tool
	for _, def := range tr.defs {
		if tr.enabled[def.Function.Name] {
			filtered = append(filtered, def)
		}
	}
	return filtered
}

// GetToolNames returns all registered tool names (both enabled and disabled)
func (tr *ToolRegistry) GetToolNames() []string {
	names := make([]string, 0, len(tr.defs))
	for _, def := range tr.defs {
		names = append(names, def.Function.Name)
	}
	return names
}

// IsToolEnabled returns whether a tool is enabled
func (tr *ToolRegistry) IsToolEnabled(name string) bool {
	return tr.enabled[name]
}

// SetToolEnabled enables or disables a tool by name.
// Disabled tools are excluded from GetTools() so the LLM will not call them.
func (tr *ToolRegistry) SetToolEnabled(name string, enabled bool) {
	tr.enabled[name] = enabled
}

// CloneEnabled creates a deep copy of the enabled state map
func (tr *ToolRegistry) CloneEnabled() map[string]bool {
	cloned := make(map[string]bool, len(tr.enabled))
	for k, v := range tr.enabled {
		cloned[k] = v
	}
	return cloned
}

// CopyEnabled copies enabled state from another map into this registry
func (tr *ToolRegistry) CopyEnabled(other map[string]bool) {
	for k, v := range other {
		tr.enabled[k] = v
	}
}

// GetTool returns the Tool definition by name
func (tr *ToolRegistry) GetTool(name string) (Tool, bool) {
	for _, def := range tr.defs {
		if def.Function.Name == name {
			return def, true
		}
	}
	return Tool{}, false
}

// Execute executes a tool call by name with context
func (tr *ToolRegistry) Execute(ctx context.Context, name string, arguments string) (any, error) {
	logutil.Debug(logSign, "orcollm: executing tool %s", name)

	handler, ok := tr.tools[name]
	if !ok {
		logutil.Error(logSign, "orcollm: tool not found: %s", name)
		return nil, fmt.Errorf("tool not found: %s", name)
	}

	// Parse arguments
	var args map[string]any
	if arguments != "" {
		if err := json.Unmarshal([]byte(arguments), &args); err != nil {
			logutil.Error(logSign, "orcollm: failed to parse arguments for tool %s: %v", name, err)
			return nil, fmt.Errorf("failed to parse arguments: %w", err)
		}
	}

	return handler(ctx, args)
}

type ToolExecutionResult struct {
	ID     string
	Result string
}

// ExecuteToolCall executes a single ToolCall with context and returns the result
func (tr *ToolRegistry) ExecuteToolCall(ctx context.Context, tc ToolCall) (ToolExecutionResult, error) {
	result, err := tr.Execute(ctx, tc.Function.Name, tc.Function.Arguments)
	if err != nil {
		logutil.Error(logSign, "orcollm: tool execution failed (%s): %v", tc.Function.Name, err)
		return ToolExecutionResult{tc.ID, err.Error()}, err
	}

	// Convert result to string
	if str, ok := result.(string); ok {
		return ToolExecutionResult{tc.ID, str}, nil
	}

	// Marshal any other type to JSON
	resultJSON, err := json.Marshal(result)
	if err != nil {
		logutil.Error(logSign, "orcollm: failed to marshal tool result (%s): %v", tc.Function.Name, err)
		return ToolExecutionResult{tc.ID, err.Error()}, fmt.Errorf("failed to marshal result: %w", err)
	}

	logutil.Debug(logSign, "orcollm: tool %s executed successfully", tc.Function.Name)
	return ToolExecutionResult{tc.ID, string(resultJSON)}, nil
}
