// orcollm - Go LLM orchestration library for OpenAI-compatible APIs.
// Copyright (c) 2026 Carlo Seghi (https://github.com/acs48)
// SPDX-License-Identifier: MIT
// Project: https://github.com/acs48/orcollm
// Licensed under the MIT License; see the LICENSE file for details.

package main

import (
	"fyne.io/fyne/v2"
	"fyne.io/fyne/v2/app"
	"fyne.io/fyne/v2/theme"
	"github.com/acs48/orcollm"
	orcollmui "github.com/acs48/orcollm/ui"
	"github.com/acs48/orcollm/ui/dashboard"
	"github.com/acs48/wesktop"
	"os"
)

// envOr returns the value of the environment variable key when it is set and
// non-empty, otherwise the provided fallback default.
func envOr(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}

func main() {
	// Create Fyne app
	myApp := app.New()
	mainWindow := wesktop.NewMainWindow(myApp, "Orcollm demo app")

	mainui := orcollmui.NewOrcoLLMUi(mainWindow.Window)

	// Add a default provider programmatically so the user doesn't have to configure it via the UI each time.
	// AddDefaultProvider returns the created *orcollm.Client for further configuration.
	provider := mainui.AddDefaultProvider("Local", envOr("ORCOLLM_BASE_URL", "http://127.0.0.1:8000"), os.Getenv("ORCOLLM_API_KEY"))
	if provider != nil {
		// Example: customize provider settings after creation
		// provider.Timeout = 10 * time.Minute
		// provider.MaxRetries = 5

		// Add a default agent bound to this provider.
		// AddDefaultAgent returns the created *orcollm.Agent for further configuration.
		agent := mainui.AddDefaultAgent("General", provider)
		if agent != nil {
			// Example: customize agent settings after creation
			// agent.SetSystemMessage("You are a helpful assistant.")
			// agent.Temperature = 0.7
			agent.SetTemperature(0.7)
			agent.SetRepetitionPenalty(1.1)
			agent.SetEnableReasoning(false)
		}
	}

	mainui.OnNewAgent = func(newAgent *orcollm.Agent, session *orcollmui.ChatWidget) {
		newAgent.AddTool(
			"show_tachometer",
			dashboard.GetCreateTachometerHandler(session.AddExtraWidgetMessage),
			dashboard.GetCreateTachometerDescription(),
			dashboard.GetCreateTachometerParameters(),
		)

		newAgent.AddTool(
			"show_histogram",
			dashboard.GetCreateHistogramHandler(session.AddExtraWidgetMessage),
			dashboard.GetCreateHistogramDescription(),
			dashboard.GetCreateHistogramParameters(),
		)

		newAgent.AddTool(
			"show_bulletgraph",
			dashboard.GetCreateBulletGraphHandler(session.AddExtraWidgetMessage),
			dashboard.GetCreateBulletGraphDescription(),
			dashboard.GetCreateBulletGraphParameters(),
		)

		newAgent.AddTool(
			"show_donutchart",
			dashboard.GetCreateDonutChartHandler(session.AddExtraWidgetMessage),
			dashboard.GetCreateDonutChartDescription(),
			dashboard.GetCreateDonutChartParameters(),
		)

		newAgent.AddTool(
			"show_bargraph",
			dashboard.GetCreateBarGraphHandler(session.AddExtraWidgetMessage),
			dashboard.GetCreateBarGraphDescription(),
			dashboard.GetCreateBarGraphParameters(),
		)

		newAgent.AddTool(
			"show_radarchart",
			dashboard.GetCreateRadarChartHandler(session.AddExtraWidgetMessage),
			dashboard.GetCreateRadarChartDescription(),
			dashboard.GetCreateRadarChartParameters(),
		)

		newAgent.AddTool(
			"show_rangeradar",
			dashboard.GetCreateRangeRadarHandler(session.AddExtraWidgetMessage),
			dashboard.GetCreateRangeRadarDescription(),
			dashboard.GetCreateRangeRadarParameters(),
		)

		newAgent.AddTool(
			"show_rangelinear",
			dashboard.GetCreateLinearRangeHandler(session.AddExtraWidgetMessage),
			dashboard.GetCreateLinearRangeDescription(),
			dashboard.GetCreateLinearRangeParameters(),
		)

		newAgent.AddTool(
			"show_circularprogress",
			dashboard.GetCreateCircularProgressHandler(session.AddExtraWidgetMessage),
			dashboard.GetCreateCircularProgressDescription(),
			dashboard.GetCreateCircularProgressParameters(),
		)

		newAgent.AddTool(
			"show_gantt",
			dashboard.GetCreateGanttChartHandler(session.AddExtraWidgetMessage),
			dashboard.GetCreateGanttChartDescription(),
			dashboard.GetCreateGanttChartParameters(),
		)

		newAgent.AddTool(
			"show_kpicard",
			dashboard.GetCreateKPICardHandler(session.AddExtraWidgetMessage),
			dashboard.GetCreateKPICardDescription(),
			dashboard.GetCreateKPICardParameters(),
		)

		newAgent.AddTool(
			"show_sparkline",
			dashboard.GetCreateSparkLineHandler(session.AddExtraWidgetMessage),
			dashboard.GetCreateSparkLineDescription(),
			dashboard.GetCreateSparkLineParameters(),
		)

		newAgent.AddWorkflow(orcollm.NewCompactHistory(&newAgent.Conversation, 0.8, nil))
	}

	mainui.OnNewSession = func(newAgent *orcollm.Agent, session *orcollmui.ChatWidget) {
		// set system message here
		newAgent.SetSystemMessage("You are an helpful assistant which helps user with the available tools. You are kind and friendly.")
	}

	mainWindow.AddLeftTab("home", theme.ComputerIcon(), nil, mainui.AppTabs)

	ribbon := wesktop.NewRibbonFromActionItem(mainui.Actions, 60, 18, 2, 2, mainWindow.StatusString, mainWindow.Window)
	mainWindow.AddRibbonTab(ribbon.GetTabItem())

	mainWindow.Window.Resize(fyne.NewSize(800, 600))

	mainWindow.Window.ShowAndRun()
}
