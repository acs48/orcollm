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

// WorkflowHistoryEntry records a single workflow execution,
// including which workflow ran and whether it produced an error.
type WorkflowHistoryEntry struct {
	Workflow Workflowable
	Error    error
	callback StreamCallback
}

// WorkflowBase provides generic workflow management that can be
// embedded into any struct needing workflow capabilities.
// This allows multiple types (Conversation, Agent, etc.) to share
// the same workflow infrastructure without code duplication.
type WorkflowBase struct {
	Workflows       []Workflowable `json:"-"`
	WorkflowHistory []WorkflowHistoryEntry
}

// AddWorkflow adds a workflow to the manager.
// The workflow will be checked during RunWorkflows() calls.
func (wb *WorkflowBase) AddWorkflow(w Workflowable) {
	wb.Workflows = append(wb.Workflows, w)
}

// RemoveWorkflow removes a workflow by its Go type name.
// Example: "llm.CompactHistory" or "*llm.CompactHistory"
func (wb *WorkflowBase) RemoveWorkflow(typeName string) {
	for i, w := range wb.Workflows {
		if fmt.Sprintf("%T", w) == typeName {
			wb.Workflows = append(wb.Workflows[:i], wb.Workflows[i+1:]...)
			break
		}
	}
}

// GetWorkflows returns a copy of the registered workflows list.
func (wb *WorkflowBase) GetWorkflows() []Workflowable {
	result := make([]Workflowable, len(wb.Workflows))
	copy(result, wb.Workflows)
	return result
}

// WorkflowCount returns the number of registered workflows.
func (wb *WorkflowBase) WorkflowCount() int {
	return len(wb.Workflows)
}

// RunWorkflows iterates over all registered workflows,
// checks if their trigger condition is met, and executes them.
// Errors are collected and returned but do not stop other workflows from running.
func (wb *WorkflowBase) RunWorkflows(callback StreamCallback, ctx context.Context, parent *Conversation) []error {
	var errs []error
	for _, w := range wb.Workflows {
		if w.CheckTrigger() {
			logutil.Debug(logSign, "orcollm: workflow %T triggered", w)

			ctxWf := ctx
			if parent.WorkflowTimeout > 0 {
				ctxWf2, cnc := context.WithTimeoutCause(ctx, parent.WorkflowTimeout, fmt.Errorf("workflow timeout expired"))
				defer cnc()
				ctxWf = ctxWf2

			}

			parent.Logger.fireWorkflowEvent(EventTypeWorkflowStart, w.String(), nil)

			err := w.Workflow(callback, ctxWf)
			wb.WorkflowHistory = append(wb.WorkflowHistory, WorkflowHistoryEntry{
				Workflow: w,
				Error:    err,
			})
			if err != nil {
				logutil.Error(logSign, "orcollm: workflow %T failed: %v", w, err)
				errs = append(errs, fmt.Errorf("workflow %T failed: %w", w, err))
			} else {
				logutil.Debug(logSign, "orcollm: workflow %T completed successfully", w)
			}

			// Pass raw Messages slice; fireEvent handles DeepCopy internally
			parent.Logger.fireWorkflowEvent(EventTypeWorkflowEnd, w.String(), parent.Messages)
		}
	}
	return errs
}

// GetWorkflowHistory returns a copy of the workflow execution history.
func (wb *WorkflowBase) GetWorkflowHistory() []WorkflowHistoryEntry {
	result := make([]WorkflowHistoryEntry, len(wb.WorkflowHistory))
	copy(result, wb.WorkflowHistory)
	return result
}

// ClearWorkflowHistory clears the workflow execution history.
func (wb *WorkflowBase) ClearWorkflowHistory() {
	wb.WorkflowHistory = nil
}

// WorkflowHistoryCount returns the number of recorded workflow executions.
func (wb *WorkflowBase) WorkflowHistoryCount() int {
	return len(wb.WorkflowHistory)
}
