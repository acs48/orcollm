// orcollm - Go LLM orchestration library for OpenAI-compatible APIs.
// Copyright (c) 2026 Carlo Seghi (https://github.com/acs48)
// SPDX-License-Identifier: MIT
// Project: https://github.com/acs48/orcollm
// Licensed under the MIT License; see the LICENSE file for details.

package dashboard

import "fyne.io/fyne/v2"

// WidgetResult is returned to the LLM after a widget is created.
type WidgetResult struct {
	WidgetID string `json:"widget_id"`
	Type     string `json:"type"`
	Title    string `json:"title"`
	Status   string `json:"status"`
}

// WidgetRenderer is the callback type used by all dashboard tool handlers.
// The UI layer (e.g., ChatWidget) supplies this callback to render the widget.
type WidgetRenderer func(canvasObject fyne.CanvasObject)
