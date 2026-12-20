// orcollm - Go LLM orchestration library for OpenAI-compatible APIs.
// Copyright (c) 2026 Carlo Seghi (https://github.com/acs48)
// SPDX-License-Identifier: MIT
// Project: https://github.com/acs48/orcollm
// Licensed under the MIT License; see the LICENSE file for details.

package orcollmui

import (
	"context"
	"fmt"
	"io"
	"strings"
	"time"

	"fyne.io/fyne/v2"
	"fyne.io/fyne/v2/container"
	"fyne.io/fyne/v2/dialog"
	"fyne.io/fyne/v2/theme"
	"fyne.io/fyne/v2/widget"
	"github.com/acs48/orcollm"
	"github.com/acs48/orcollm/rag"
	"github.com/acs48/orcollm/rag/raghttp"
	"github.com/acs48/wesktop"
)

type OrcoLLMUi struct {
	Actions *wesktop.ActionItem

	createProviderAction *wesktop.ActionItem
	cancelProviderAction *wesktop.ActionItem
	selectProviderAction *wesktop.ActionItem
	providersAction      []*wesktop.ActionItem
	configProviderAction *wesktop.ActionItem
	deleteProviderAction *wesktop.ActionItem
	providers            []*orcollm.Client
	providersFormgen     []*wesktop.FormGenUtility
	selectedProvider     int
	connectionCtx        context.Context
	connectionCancel     context.CancelFunc

	createAgentAction *wesktop.ActionItem
	selectAgentAction *wesktop.ActionItem
	agentsAction      []*wesktop.ActionItem
	configAgentAction *wesktop.ActionItem
	deleteAgentAction *wesktop.ActionItem
	toolsAction       *wesktop.ActionItem
	agents            []*orcollm.Agent
	agentsFormgen     []*wesktop.FormGenUtility
	selectedAgent     int
	OnNewAgent        func(*orcollm.Agent, *ChatWidget)

	AppTabs      *container.AppTabs
	OnNewSession func(*orcollm.Agent, *ChatWidget)

	ragAction       *wesktop.ActionItem
	localRAG        *rag.RAGServer
	ragConfigDialog *wesktop.FormGenUtility

	remoteRAG          *raghttp.Connector
	remoteRAGConfig    *rag.RAGConfig
	remoteRAGConfigDlg *wesktop.FormGenUtility

	w fyne.Window
}

func NewOrcoLLMUi(w fyne.Window) *OrcoLLMUi {
	olu := &OrcoLLMUi{
		providers:        make([]*orcollm.Client, 10),
		providersAction:  make([]*wesktop.ActionItem, 10),
		providersFormgen: make([]*wesktop.FormGenUtility, 10),
		selectedProvider: -1,

		agents:        make([]*orcollm.Agent, 10),
		agentsAction:  make([]*wesktop.ActionItem, 10),
		agentsFormgen: make([]*wesktop.FormGenUtility, 10),
		selectedAgent: -1,

		ragAction: wesktop.NewActionItem("RAG", "", false, false, []fyne.Resource{}, false, true, false, 0, nil, []*wesktop.ActionItem{}),
		AppTabs:   container.NewAppTabs(),

		w: w,
	}

	olu.AppTabs.SetTabLocation(container.TabLocationLeading)

	// provider configuration actions
	olu.createProviderAction = wesktop.NewActionItem("New provider", "Create a new llm provider", true, false, []fyne.Resource{theme.ContentAddIcon()}, false, false, false, 0, olu.NewProvider, nil)
	olu.cancelProviderAction = wesktop.NewActionItem("Cancel", "Cancel hanging connection", true, false, []fyne.Resource{theme.CancelIcon()}, false, true, false, 0, olu.cancelTestCall, nil)
	olu.selectProviderAction = wesktop.NewActionItem("Select...", "Select provider", true, true, []fyne.Resource{}, false, false, false, 0, nil, nil)
	olu.configProviderAction = wesktop.NewActionItem("Configure provider", "Configure selected provider", false, false, []fyne.Resource{theme.SettingsIcon()}, false, false, false, 0, olu.ConfigProvider, nil)
	olu.deleteProviderAction = wesktop.NewActionItem("Remove provider", "Delete selected provider", false, false, []fyne.Resource{theme.ContentRemoveIcon()}, false, false, false, 0, olu.DeleteProvider, nil)

	olu.createAgentAction = wesktop.NewActionItem("New agent", "Create a new agent", true, false, []fyne.Resource{theme.ContentAddIcon()}, false, false, false, 0, olu.NewAgent, nil)
	olu.selectAgentAction = wesktop.NewActionItem("Select...", "Select agent", true, true, []fyne.Resource{}, false, false, false, 0, nil, nil)
	olu.configAgentAction = wesktop.NewActionItem("Configure agent", "Configure selected agent (for new sessions)", false, false, []fyne.Resource{theme.SettingsIcon()}, false, false, false, 0, olu.ConfigAgent, nil)
	olu.deleteAgentAction = wesktop.NewActionItem("Remove agent", "Delete selected agent", false, false, []fyne.Resource{theme.ContentRemoveIcon()}, false, false, false, 0, olu.DeleteAgent, nil)

	olu.toolsAction = wesktop.NewActionItem("Tools", "Enable or disable tools for the active session", true, false, []fyne.Resource{theme.SettingsIcon()}, false, false, false, 0, olu.showToolsDialog, nil)

	for i := range olu.providersAction {
		curI := i
		olu.providersAction[i] =
			wesktop.NewActionItem("Provider", "", true, false, []fyne.Resource{}, false, true, false, 0, func(i int) {
				if olu.providers[curI] != nil {
					olu.selectProviderAction.SetName(olu.providers[curI].Name)
					olu.selectedProvider = curI
				}
			}, nil)
	}
	olu.selectProviderAction.SetActions(olu.providersAction...)

	// Initialize agents slice and action items
	for i := range olu.agentsAction {
		curI := i
		olu.agentsAction[i] =
			wesktop.NewActionItem("Agent", "", true, false, []fyne.Resource{}, false, true, false, 0, func(i int) {
				if olu.agents[curI] != nil {
					olu.selectAgentAction.SetName(olu.agents[curI].Name)
					olu.selectedAgent = curI
				}
			}, nil)
	}
	olu.selectAgentAction.SetActions(olu.agentsAction...)

	// Complete action structure
	olu.Actions = wesktop.NewActionItem("Home", "Home menu", true, false, []fyne.Resource{theme.ComputerIcon()}, false, false, false, 0, nil, []*wesktop.ActionItem{
		wesktop.NewActionItem("Provider", "LLM provider OpenAI API endpoint", true, false, []fyne.Resource{theme.ComputerIcon()}, false, false, false, 0, nil, []*wesktop.ActionItem{
			olu.createProviderAction, olu.cancelProviderAction,
			wesktop.NewActionItem("Provider configuration", "", true, false, []fyne.Resource{theme.ComputerIcon()}, false, false, false, 0, nil, []*wesktop.ActionItem{
				olu.selectProviderAction,
				wesktop.NewActionItem("Provider selection configuration", "", true, false, []fyne.Resource{theme.ComputerIcon()}, false, false, false, 0, nil, []*wesktop.ActionItem{
					olu.configProviderAction,
					olu.deleteProviderAction,
				}),
			}),
		}),
		wesktop.NewActionItem("Agent", "Agent configuration menu", true, false, []fyne.Resource{theme.ComputerIcon()}, false, false, false, 0, nil, []*wesktop.ActionItem{
			olu.createAgentAction,
			wesktop.NewActionItem("Agent configuration", "", true, false, []fyne.Resource{theme.ComputerIcon()}, false, false, false, 0, nil, []*wesktop.ActionItem{
				olu.selectAgentAction,
				wesktop.NewActionItem("Agent selection configuration", "", true, false, []fyne.Resource{theme.ComputerIcon()}, false, false, false, 0, nil, []*wesktop.ActionItem{
					olu.configAgentAction,
					olu.deleteAgentAction,
				}),
			}),
		}),
		wesktop.NewActionItem("Sessions", "", false, false, []fyne.Resource{}, false, false, false, 0, nil, []*wesktop.ActionItem{
			wesktop.NewActionItem("New session", "Create a new agent session", true, false, []fyne.Resource{theme.ContentAddIcon()}, false, false, false, 0, olu.NewSession, nil),
			wesktop.NewActionItem("Session management", "", true, false, nil, false, false, false, 0, nil, []*wesktop.ActionItem{
				wesktop.NewActionItem("Rename", "Rename selected session", true, false, []fyne.Resource{theme.ViewRestoreIcon()}, false, false, false, 0, olu.RenameSession, nil),
				wesktop.NewActionItem("Delete", "Delete selected session", true, false, []fyne.Resource{theme.ContentRemoveIcon()}, false, false, false, 0, olu.DeleteSession, nil),
			}),
			olu.toolsAction,
			wesktop.NewActionItem("Update agent", "Refresh agent in the session with selected agent", true, false, []fyne.Resource{theme.ViewRefreshIcon()}, false, false, false, 0, olu.UpdateSession, nil),
		}),
		olu.ragAction,
	})

	return olu
}

func (olu *OrcoLLMUi) cancelTestCall(int) {
	if olu.connectionCancel != nil {
		olu.connectionCancel()
	}
}

func (olu *OrcoLLMUi) testCall(newClient *orcollm.Client) {
	err := newClient.TestCall(olu.connectionCtx)

	// All UI updates must be on Fyne's main thread
	fyne.Do(func() {
		// Restore button states after test completes
		olu.createProviderAction.Hide(false)
		olu.createProviderAction.Disable(false)
		olu.createAgentAction.Disable(false)
		olu.cancelProviderAction.Hide(true)

		if olu.connectionCancel != nil {
			olu.connectionCancel()
		}

		if err != nil {
			// Test failed - show error (provider was already added per design)
			dialog.ShowError(fmt.Errorf("provider test failed: %w", err), olu.w)
		}
	})
}

// AddDefaultProvider adds a provider programmatically without requiring UI interaction.
// The provider is immediately available for selection (selectedProvider is set to it).
// Name is the friendly display name, baseURL is the OpenAI-compatible endpoint, and apiKey can be empty.
// Returns the created *orcollm.Client so the caller can apply further configuration via setter methods.
func (olu *OrcoLLMUi) AddDefaultProvider(name, baseURL, apiKey string) *orcollm.Client {
	newClient := orcollm.NewClient(baseURL, apiKey)
	newClient.Name = name

	// Find first available slot
	curSz := -1
	for i := range olu.providers {
		if olu.providers[i] == nil {
			curSz = i
			break
		}
	}
	if curSz == -1 {
		return nil
	}

	olu.providers[curSz] = newClient
	olu.providersFormgen[curSz] = wesktop.NewFormGenDialog([]any{newClient}, "Configure provider", "Ooook", "Cancel", func(b bool) {
		if !b {
			return
		}
		olu.selectProviderAction.SetName(newClient.Name)
	}, olu.w, fyne.NewSize(800, 600))

	olu.providersAction[curSz].SetName(name)
	olu.providersAction[curSz].Hide(false)

	// Set as selected provider
	olu.selectedProvider = curSz
	olu.selectProviderAction.SetName(name)

	return newClient
}

// AddDefaultAgent adds an agent programmatically without requiring UI interaction.
// The agent is immediately available for selection (selectedAgent is set to it).
// Name is the friendly display name, provider is the *orcollm.Client to bind the agent to.
// Returns the created *orcollm.Agent so the caller can apply further configuration via setter methods.
// Returns nil if no slot is available or the provider is nil.
func (olu *OrcoLLMUi) AddDefaultAgent(name string, provider *orcollm.Client) *orcollm.Agent {
	if provider == nil {
		return nil
	}

	newAgent := orcollm.NewAgent("", provider)
	newAgent.Name = name

	// Find first available slot
	curSz := -1
	for i := range olu.agents {
		if olu.agents[i] == nil {
			curSz = i
			break
		}
	}
	if curSz == -1 {
		return nil
	}

	olu.agents[curSz] = newAgent
	olu.agentsFormgen[curSz] = wesktop.NewFormGenDialog([]any{newAgent}, "Configure agent", "Ooook", "Cancel", func(b bool) {
		if !b {
			return
		}
		olu.selectAgentAction.SetName(newAgent.Name)
	}, olu.w, fyne.NewSize(800, 600))

	olu.agentsAction[curSz].SetName(name)
	olu.agentsAction[curSz].Hide(false)

	// Set as selected agent
	olu.selectedAgent = curSz
	olu.selectAgentAction.SetName(name)

	return newAgent
}

func (olu *OrcoLLMUi) NewProvider(int) {
	newClient := orcollm.NewEmptyClient()

	formgen := wesktop.NewFormGenDialog([]any{newClient}, "Configure provider", "Ooook", "Cancel", func(b bool) {
		if !b {
			return
		}

		// Initialize the HTTP client with default settings for test call
		newClient.Init(newClient.BaseURL, newClient.ApiKey,
			5*time.Minute, 10, 90*time.Second)

		// Hide create button, show cancel button, disable provider/agent actions during test
		olu.createProviderAction.Hide(true)
		olu.createProviderAction.Disable(true)
		olu.createAgentAction.Disable(true)
		olu.cancelProviderAction.Hide(false)

		// Create context with 10s timeout for test call
		olu.connectionCtx, olu.connectionCancel = context.WithTimeout(context.Background(), 10*time.Second)

		// Run test call in a goroutine
		go olu.testCall(newClient)

		// Test successful - add to providers and set as selected
		curSz := -1
		for i := range olu.providers {
			if olu.providers[i] == nil {
				curSz = i
				break
			}
		}
		if curSz == -1 {
			dialog.ShowError(fmt.Errorf("max number of connections exceeded"), olu.w)
			return
		}

		olu.providers[curSz] = newClient
		olu.providersFormgen[curSz] = wesktop.NewFormGenDialog([]any{newClient}, "Configure agent", "Ooook", "Cancel", func(b bool) {
			if !b {
				return
			}
			olu.selectProviderAction.SetName(newClient.Name)
		}, olu.w, fyne.NewSize(800, 600))

		olu.selectProviderAction.SetName(newClient.Name)

		olu.providersAction[curSz].SetName(newClient.Name)
		olu.providersAction[curSz].Hide(false)

		olu.selectedProvider = curSz

	}, olu.w, fyne.NewSize(800, 600))

	formgen.ShowScrollableDialog(wesktop.KeepStructExceptOnFirstShow)
}

func (olu *OrcoLLMUi) ConfigProvider(int) {
	if olu.selectedProvider < 0 {
		return
	}

	olu.providersFormgen[olu.selectedProvider].ShowScrollableDialog(wesktop.KeepStruct)
}

func (olu *OrcoLLMUi) DeleteProvider(int) {
	if olu.selectedProvider < 0 {
		dialog.ShowInformation("Delete provider", "No provider selected", olu.w)
		return
	}

	// Confirm deletion
	dialog.ShowConfirm(
		"Delete provider",
		fmt.Sprintf("Are you sure you want to delete provider \"%s\"?", olu.providers[olu.selectedProvider].Name),
		func(confirmed bool) {
			if !confirmed {
				return
			}

			// Remove from providers slice, formgenslice, actions slice
			olu.providers[olu.selectedProvider] = nil
			olu.providersFormgen[olu.selectedProvider] = nil
			olu.providersAction[olu.selectedProvider].Hide(true)

			// Find the next available provider to set as selected
			olu.selectedProvider = -1
			olu.selectProviderAction.SetName("Select...")
		},
		olu.w,
	)
}

func (olu *OrcoLLMUi) NewAgent(int) {
	if olu.selectedProvider < 0 {
		dialog.ShowInformation("New agent", "No provider selected. Please create/select a provider first.", olu.w)
		return
	}

	// Create a new agent with the selected provider
	newAgent := orcollm.NewAgent("", olu.providers[olu.selectedProvider])

	formgen := wesktop.NewFormGenDialog([]any{newAgent}, "Configure agent", "Ooook", "Cancel", func(b bool) {
		if !b {
			return
		}

		// Find first available slot
		curSz := -1
		for i := range olu.agents {
			if olu.agents[i] == nil {
				curSz = i
				break
			}
		}
		if curSz == -1 {
			dialog.ShowError(fmt.Errorf("max number of agents exceeded"), olu.w)
			return
		}

		olu.agents[curSz] = newAgent
		agentName := newAgent.Name

		olu.agentsFormgen[curSz] = wesktop.NewFormGenDialog([]any{newAgent}, "Configure agent", "Ooook", "Cancel", func(b bool) {
			if !b {
				return
			}
			olu.selectAgentAction.SetName(agentName)
		}, olu.w, fyne.NewSize(800, 600))

		// Update action item name with agent friendly name

		olu.agentsAction[curSz].SetName(agentName)
		olu.agentsAction[curSz].Hide(false)

		// Set as selected agent
		olu.selectedAgent = curSz
		olu.selectAgentAction.SetName(agentName)

	}, olu.w, fyne.NewSize(800, 600))

	formgen.ShowTabbedScrollableDialog(wesktop.KeepStruct)
}

func (olu *OrcoLLMUi) ConfigAgent(int) {
	if olu.selectedAgent < 0 {
		dialog.ShowInformation("Configure agent", "No agent selected", olu.w)
		return
	}

	olu.agentsFormgen[olu.selectedAgent].ShowTabbedScrollableDialog(wesktop.KeepStruct)
}

func (olu *OrcoLLMUi) DeleteAgent(int) {
	if olu.selectedAgent < 0 {
		dialog.ShowInformation("Delete agent", "No agent selected", olu.w)
		return
	}

	// Confirm deletion
	dialog.ShowConfirm(
		"Delete agent",
		fmt.Sprintf("Are you sure you want to delete agent \"%s\"?", olu.agents[olu.selectedAgent].Name),
		func(confirmed bool) {
			if !confirmed {
				return
			}

			// Remove from agents slice
			olu.agents[olu.selectedAgent] = nil
			olu.agentsFormgen[olu.selectedAgent] = nil
			olu.agentsAction[olu.selectedAgent].Hide(true)

			// Clear selection and find next available agent
			olu.selectedAgent = -1
			olu.selectAgentAction.SetName("Select...")

		},
		olu.w,
	)
}

func (olu *OrcoLLMUi) GetSelectedAgent() *orcollm.Agent {
	if olu.selectedAgent < 0 {
		return nil
	}
	return olu.agents[olu.selectedAgent]
}

func (olu *OrcoLLMUi) NewSession(int) {
	if olu.selectedAgent < 0 {
		dialog.ShowInformation("New session", "No agent selected. Please select an agent first.", olu.w)
		return
	}

	agent := olu.agents[olu.selectedAgent].Clone(false, false)
	chatWidget := NewChatWidget(agent, olu.w)
	ti := container.NewTabItem("New session", chatWidget)
	if olu.OnNewAgent != nil {
		olu.OnNewAgent(agent, chatWidget)
	}

	//Add rename workflow after ti is created so the callback can close over the correct tab
	agent.AddWorkflow(NewRenameWorkflow(&agent.Conversation, func(name string) {
		fyne.Do(func() {
			ti.Text = name
			olu.AppTabs.Refresh()
		})
	}))

	olu.AppTabs.Append(ti)
	if olu.OnNewSession != nil {
		olu.OnNewSession(agent, chatWidget)
	}
	olu.AppTabs.Select(ti)
}

// SetSelectedTabText sets the text of the currently selected tab.
// Used by the RenameWorkflow to update the tab title with the suggested name.
func (olu *OrcoLLMUi) SetSelectedTabText(name string) {
	fyne.Do(func() {
		ti := olu.AppTabs.Selected()
		if ti != nil {
			ti.Text = name
			olu.AppTabs.Refresh()
		}
	})
}

func (olu *OrcoLLMUi) RenameSession(int) {
	// renames tab of selected session
	ti := olu.AppTabs.Selected()
	if ti != nil {
		entry := widget.NewEntry()
		entry.SetPlaceHolder(ti.Text)
		entry.Validator = func(s string) error {
			if strings.TrimSpace(entry.Text) == "" {
				return fmt.Errorf("please add new name")
			}
			if len(strings.TrimSpace(entry.Text)) > 15 {
				return fmt.Errorf("name too long")
			}
			return nil
		}
		f := dialog.NewForm(
			"Set name",
			"Ok", "Cancel",
			[]*widget.FormItem{widget.NewFormItem("New name", entry)},
			func(b bool) {
				if b {
					ti.Text = strings.TrimSpace(entry.Text)
					olu.AppTabs.Refresh()
				}
			},
			olu.w,
		)

		f.Resize(fyne.NewSize(640, 240))
		f.Show()
	}
}

func (olu *OrcoLLMUi) DeleteSession(int) {
	// delete tab for selected session
	ti := olu.AppTabs.Selected()
	if ti == nil {
		dialog.ShowInformation("Delete session", "No session selected.", olu.w)
		return
	}

	dialog.NewConfirm("Warning", "Delete current session?", func(b bool) {
		if b {
			cw := ti.Content.(*ChatWidget)
			if cw.cancelLLMTask != nil {
				cw.cancelLLMTask()
			}
			olu.AppTabs.Remove(ti)
			olu.AppTabs.Refresh()
		}
	}, olu.w).Show()

}

func (olu *OrcoLLMUi) UpdateSession(int) {
	// Replace the session agent with a clone of the selected agent, preserving message history
	var agent *orcollm.Agent
	if selAgent := olu.selectedAgent; selAgent < 0 {
		dialog.ShowInformation("Update session", "No agent selected. Please select an agent first.", olu.w)
		return
	}
	agent = olu.agents[olu.selectedAgent]

	ti := olu.AppTabs.Selected()
	if ti == nil {
		dialog.ShowInformation("Update session", "No session selected.", olu.w)
		return
	}

	chatWidget := ti.Content.(*ChatWidget)

	// Check if there's a running LLM task
	hasRunningTask := chatWidget.ctx != nil

	var confirmMsg string
	if hasRunningTask {
		confirmMsg = "There is a running LLM task that will be cancelled. Replace session agent with selected agent settings (preserving history)?"
	} else {
		confirmMsg = "Replace session agent with selected agent settings (preserving history)?"
	}

	dialog.NewConfirm("Update session", confirmMsg, func(b bool) {
		if b {
			// Cancel and wait for any running LLM task to complete
			if chatWidget.ctx != nil {
				if chatWidget.cancelLLMTask != nil {
					chatWidget.cancelLLMTask()
				}
				<-chatWidget.ctx.Done() // Wait for goroutine to fully exit
			}

			oldAgent := chatWidget.agent
			history := oldAgent.GetMessages()

			// Save current session tool enabled state before replacing agent
			oldEnabled := oldAgent.ToolRegistry.CloneEnabled()

			// Clone the selected agent without tools (they will be recreated by OnNewAgent callback)
			newAgent := agent.Clone(false, false)
			if olu.OnNewAgent != nil {
				olu.OnNewAgent(newAgent, chatWidget)
			}

			// Restore enabled state for tools that exist in both old and new agent
			for toolName, enabled := range oldEnabled {
				if newAgent.ToolRegistry.IsToolEnabled(toolName) {
					newAgent.ToolRegistry.SetToolEnabled(toolName, enabled)
				}
			}

			// Pass the old message history to the new agent
			newAgent.SetMessages(history)

			// Replace the session agent with the new agent
			chatWidget.SetAgent(newAgent)

			// Add rename workflow if the session hasn't been renamed yet
			if ti.Text == "New session" {
				newAgent.AddWorkflow(NewRenameWorkflow(&newAgent.Conversation, func(name string) {
					fyne.Do(func() {
						ti.Text = name
						olu.AppTabs.Refresh()
					})
				}))
			}
		}
	}, olu.w).Show()
}

// showToolsDialog opens a dialog with a grid view showing all tools in the current session
// with checkboxes for enabling/disabling each tool.
func (olu *OrcoLLMUi) showToolsDialog(int) {
	ti := olu.AppTabs.Selected()
	if ti == nil {
		dialog.ShowInformation("Tools", "No session selected.", olu.w)
		return
	}

	chatWidget := ti.Content.(*ChatWidget)
	agent := chatWidget.GetAgent()
	if agent == nil {
		dialog.ShowInformation("Tools", "No agent in current session.", olu.w)
		return
	}

	toolNames := agent.ToolRegistry.GetToolNames()
	if len(toolNames) == 0 {
		dialog.ShowInformation("Tools", "No tools registered in this session.", olu.w)
		return
	}

	// Build a list of checkboxes, one per tool
	var checkBoxes []*widget.Check
	var descriptions []*widget.Label

	for _, name := range toolNames {
		enabled := agent.ToolRegistry.IsToolEnabled(name)

		// Get tool info for description
		desc := ""
		if tool, ok := agent.ToolRegistry.GetTool(name); ok {
			desc = tool.Function.Description
		}

		cb := widget.NewCheck(name, func(bool) {})
		cb.Checked = enabled
		checkBoxes = append(checkBoxes, cb)

		dlbl := widget.NewLabel(desc)
		dlbl.Truncation = fyne.TextTruncateClip
		dlbl.Wrapping = fyne.TextWrapWord
		descriptions = append(descriptions, dlbl)
	}

	mainVbox := container.NewVBox()

	for i := range checkBoxes {
		gridItem := container.New(
			&wesktop.GridWithSizedColumns{Cols: 2, RelativeSizes: []float32{30, 70}},
			checkBoxes[i], descriptions[i],
		)
		mainVbox.Add(gridItem)
	}

	mainScroll := container.NewVScroll(mainVbox)

	mainDialog := dialog.NewCustomConfirm("Session Tools", "Apply", "Cancel", mainScroll, func(b bool) {
		if b {
			for i, cb := range checkBoxes {
				agent.ToolRegistry.SetToolEnabled(toolNames[i], cb.Checked)
			}
			dialog.ShowInformation("Tools", "Tool settings updated.", olu.w)
		}
	}, olu.w)

	mainDialog.Resize(fyne.NewSize(600, 400))
	mainDialog.Show()
}

func (olu *OrcoLLMUi) AddLocalRAGConfig(ragServer *rag.RAGServer) {
	olu.localRAG = ragServer

	interfaces := make([]any, 0)
	if ragServer.Embedder != nil {
		interfaces = append(interfaces, ragServer.Embedder)
	}
	if ragServer.Chunker != nil {
		interfaces = append(interfaces, ragServer.Chunker)
	}
	if ragServer.CosineSimilarity != nil {
		interfaces = append(interfaces, ragServer.CosineSimilarity)
	}
	if ragServer.MMRSelector != nil {
		interfaces = append(interfaces, ragServer.MMRSelector)
	}
	olu.ragConfigDialog = wesktop.NewFormGenDialog(interfaces, "Configure RAG", "Apply", "Cancel", func(b bool) {
		if b {
			// Re-init the embedder so URL/Key/Param changes take effect.
			olu.localRAG.Embedder.Init()

			// The FormGen dialog edits the live structs in-place on localRAG,
			// so GetConfig already reflects the new values. Re-apply so that
			// cosine / mmr / chunker changes take effect without a restart.
			cfg := olu.localRAG.GetConfig()
			olu.localRAG.SetConfig(cfg)
		}
	}, olu.w, fyne.NewSize(800, 600))

	olu.ragAction.AppendActions(
		wesktop.NewActionItem("Settings", "Settings for Local RAG Server", true, false, []fyne.Resource{theme.SettingsIcon()}, false, false, false, 0, func(i int) {
			olu.ragConfigDialog.ShowTabbedScrollableDialog(wesktop.KeepStruct)
		}, nil),
		wesktop.NewActionItem("Add document", "Add new documents to RAG Server", true, false, []fyne.Resource{theme.ContentAddIcon()}, false, false, false, 0, func(i int) {
			olu.showAddDocumentDialog()
		}, nil),
		wesktop.NewActionItem("List documents", "List indexed documents", true, false, []fyne.Resource{theme.ListIcon()}, false, false, false, 0, func(i int) {
			olu.showListDocumentsDialog()
		}, nil),
		wesktop.NewActionItem("Delete document", "Delete an indexed document", true, false, []fyne.Resource{theme.ContentRemoveIcon()}, false, false, false, 0, func(i int) {
			olu.showDeleteDocumentDialog()
		}, nil),
	)
}

// AddRemoteRAGConfig adds a remote RAG endpoint accessible via HTTP REST API.
// The caller decides whether the agent uses RAG and how; this only configures the UI.
func (olu *OrcoLLMUi) AddRemoteRAGConfig(connector *raghttp.Connector) {
	olu.remoteRAG = connector
	olu.remoteRAGConfig = &rag.RAGConfig{}

	// Fetch current config from server asynchronously and populate form.
	go func() {
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		cfg, err := connector.GetConfig(ctx)
		if err != nil {
			fyne.Do(func() {
				dialog.ShowError(fmt.Errorf("failed to fetch remote RAG config: %w", err), olu.w)
			})
			return
		}
		fyne.Do(func() {
			if v, ok := cfg["cosine_top_k"].(float64); ok {
				olu.remoteRAGConfig.CosineTopK = int(v)
			}
			if v, ok := cfg["cosine_min_p"].(float64); ok {
				olu.remoteRAGConfig.CosineMinP = float32(v)
			}
			if v, ok := cfg["cosine_enabled"].(bool); ok {
				olu.remoteRAGConfig.CosineEnable = v
			}
			if v, ok := cfg["mmr_top_k"].(float64); ok {
				olu.remoteRAGConfig.MMRTopK = int(v)
			}
			if v, ok := cfg["mmr_lambda"].(float64); ok {
				olu.remoteRAGConfig.MMRLambda = float32(v)
			}
			if v, ok := cfg["mmr_enabled"].(bool); ok {
				olu.remoteRAGConfig.MMREnable = v
			}
		})
	}()

	olu.remoteRAGConfigDlg = wesktop.NewFormGenDialog([]any{olu.remoteRAGConfig}, "Remote RAG Configuration", "Apply", "Cancel", func(b bool) {
		if !b {
			return
		}

		// Build partial config map: only send fields that differ from defaults
		cfg := make(map[string]interface{})
		cfg["cosine_top_k"] = olu.remoteRAGConfig.CosineTopK
		cfg["cosine_min_p"] = olu.remoteRAGConfig.CosineMinP
		cfg["cosine_enabled"] = olu.remoteRAGConfig.CosineEnable
		cfg["mmr_top_k"] = olu.remoteRAGConfig.MMRTopK
		cfg["mmr_lambda"] = olu.remoteRAGConfig.MMRLambda
		cfg["mmr_enabled"] = olu.remoteRAGConfig.MMREnable

		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()

		err := connector.SetConfig(ctx, cfg)
		if err != nil {
			dialog.ShowError(fmt.Errorf("failed to apply remote RAG config: %w", err), olu.w)
			return
		}
		dialog.ShowInformation("Remote RAG", "Configuration applied successfully.", olu.w)
	}, olu.w, fyne.NewSize(600, 400))

	olu.ragAction.AppendActions(
		wesktop.NewActionItem("Settings", "Settings for Remote RAG Server", true, false, []fyne.Resource{theme.SettingsIcon()}, false, false, false, 0, func(i int) {
			olu.remoteRAGConfigDlg.ShowTabbedScrollableDialog(wesktop.KeepStruct)
		}, nil),
		wesktop.NewActionItem("Add document", "Add new documents to Remote RAG Server", true, false, []fyne.Resource{theme.ContentAddIcon()}, false, false, false, 0, func(i int) {
			olu.showRemoteAddDocumentDialog()
		}, nil),
		wesktop.NewActionItem("List documents", "List indexed documents on Remote RAG", true, false, []fyne.Resource{theme.ListIcon()}, false, false, false, 0, func(i int) {
			olu.showRemoteListDocumentsDialog()
		}, nil),
		wesktop.NewActionItem("Delete document", "Delete an indexed document on Remote RAG", true, false, []fyne.Resource{theme.ContentRemoveIcon()}, false, false, false, 0, func(i int) {
			olu.showRemoteDeleteDocumentDialog()
		}, nil),
	)
}

// showAddDocumentDialog opens a file picker (direct user gesture for WASM compat),
// then shows a confirmation dialog with metadata fields after file is selected.
// Two-step flow ensures the file picker is triggered from a top-level user gesture,
// which is required by browsers in WASM mode.
func (olu *OrcoLLMUi) showAddDocumentDialog() {
	if olu.localRAG == nil {
		dialog.ShowInformation("Add document", "RAG server not configured.", olu.w)
		return
	}

	// Step 1: Open file picker directly (top-level user gesture — WASM compatible)
	wesktop.ShowNativeFilePicker(func(reader fyne.URIReadCloser, err error) {

		if err != nil {
			dialog.ShowError(err, olu.w)
			return
		}
		if reader == nil {
			return
		}
		defer reader.Close()

		// Read file content via Fyne's URI reader (WASM-compatible)
		fileContent, err := io.ReadAll(reader)
		if err != nil {
			dialog.ShowError(fmt.Errorf("failed to read file: %w", err), olu.w)
			return
		}
		fileName := reader.URI().Name()

		// Step 2: Show confirmation dialog with metadata fields
		olu.showAddDocumentConfirm(fileName, fileContent)
	}, olu.w)
}

// showAddDocumentConfirm shows the metadata confirmation dialog after a file has been selected.
func (olu *OrcoLLMUi) showAddDocumentConfirm(fileName string, fileContent []byte) {

	sourceEntry := widget.NewEntry()
	sourceEntry.SetText(fileName)
	sourceEntry.Disable()

	tagsEntry := widget.NewEntry()
	tagsEntry.SetPlaceHolder("Comma-separated tags (e.g. project, docs)")

	form := widget.NewForm(
		widget.NewFormItem("Source", sourceEntry),
		widget.NewFormItem("Tags", tagsEntry),
	)

	content := container.NewBorder(nil, nil, nil, nil, form)

	dialog.ShowCustomConfirm("Add Document to RAG", "Add", "Cancel", content, func(b bool) {
		if !b {
			return
		}

		source := fileName
		if source == "" {
			source = "unknown"
		}

		// Parse comma-separated tags
		var tags []string
		if strings.TrimSpace(tagsEntry.Text) != "" {
			for _, t := range strings.Split(tagsEntry.Text, ",") {
				t = strings.TrimSpace(t)
				if t != "" {
					tags = append(tags, t)
				}
			}
		}

		metadata := &rag.DocMetadata{Tags: tags}

		// Show a waiting indicator
		dialog.ShowInformation("Adding document", fmt.Sprintf("Indexing %s ...", source), olu.w)

		// Run indexing in a goroutine to avoid blocking the UI
		go func() {
			ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
			defer cancel()

			err := olu.localRAG.AddDocumentFromContent(ctx, source, fileContent, metadata)
			fyne.Do(func() {
				if err != nil {
					dialog.ShowError(fmt.Errorf("failed to add document '%s': %w", source, err), olu.w)
					return
				}
				chunksCtx, chunksCancel := context.WithTimeout(context.Background(), 10*time.Second)
				defer chunksCancel()
				chunks, docs, _ := olu.localRAG.Count(chunksCtx)
				dialog.ShowInformation(
					"Document added",
					fmt.Sprintf("'%s' indexed successfully.\nTotal: %d documents, %d chunks", source, docs, chunks),
					olu.w,
				)
			})
		}()
	}, olu.w)
}

// showRemoteAddDocumentDialog opens a file picker (direct user gesture for WASM compat),
// then shows a confirmation dialog with metadata fields after file is selected.
// Two-step flow ensures the file picker is triggered from a top-level user gesture,
// which is required by browsers in WASM mode.
func (olu *OrcoLLMUi) showRemoteAddDocumentDialog() {
	if olu.remoteRAG == nil {
		dialog.ShowInformation("Add document", "Remote RAG server not configured.", olu.w)
		return
	}

	// Step 1: Open file picker directly (top-level user gesture — WASM compatible)
	wesktop.ShowNativeFilePicker(func(reader fyne.URIReadCloser, err error) {

		if err != nil {
			dialog.ShowError(err, olu.w)
			return
		}
		if reader == nil {
			return
		}
		defer reader.Close()

		// Read file content via Fyne's URI reader (WASM-compatible)
		fileContent, err := io.ReadAll(reader)
		if err != nil {
			dialog.ShowError(fmt.Errorf("failed to read file: %w", err), olu.w)
			return
		}
		fileName := reader.URI().Name()

		// Step 2: Show confirmation dialog with metadata fields
		olu.showRemoteAddDocumentConfirm(fileName, fileContent)
	}, olu.w)
}

// showRemoteAddDocumentConfirm shows the metadata confirmation dialog after a file has been selected.
func (olu *OrcoLLMUi) showRemoteAddDocumentConfirm(fileName string, fileContent []byte) {

	sourceEntry := widget.NewEntry()
	sourceEntry.SetText(fileName)
	sourceEntry.Disable()

	tagsEntry := widget.NewEntry()
	tagsEntry.SetPlaceHolder("Comma-separated tags (e.g. project, docs)")

	form := widget.NewForm(
		widget.NewFormItem("Source", sourceEntry),
		widget.NewFormItem("Tags", tagsEntry),
	)

	content := container.NewBorder(nil, nil, nil, nil, form)

	dialog.ShowCustomConfirm("Add Document to Remote RAG", "Add", "Cancel", content, func(b bool) {
		if !b {
			return
		}

		source := fileName
		if source == "" {
			source = "unknown"
		}

		// Parse comma-separated tags
		var tags []string
		if strings.TrimSpace(tagsEntry.Text) != "" {
			for _, t := range strings.Split(tagsEntry.Text, ",") {
				t = strings.TrimSpace(t)
				if t != "" {
					tags = append(tags, t)
				}
			}
		}

		metadata := &rag.DocMetadata{Tags: tags}

		// Show a waiting indicator
		dialog.ShowInformation("Adding document", fmt.Sprintf("Indexing %s ...", source), olu.w)

		// Run indexing in a goroutine to avoid blocking the UI
		go func() {
			ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
			defer cancel()

			err := olu.remoteRAG.AddDocumentFromContent(ctx, source, fileContent, metadata)
			fyne.Do(func() {
				if err != nil {
					dialog.ShowError(fmt.Errorf("failed to add document '%s': %w", source, err), olu.w)
					return
				}
				chunksCtx, chunksCancel := context.WithTimeout(context.Background(), 10*time.Second)
				defer chunksCancel()
				chunks, docs, countErr := olu.remoteRAG.Count(chunksCtx)
				if countErr != nil {
					dialog.ShowInformation("Document added", fmt.Sprintf("'%s' indexed successfully.", source), olu.w)
					return
				}
				dialog.ShowInformation(
					"Document added",
					fmt.Sprintf("'%s' indexed successfully.\nTotal: %d documents, %d chunks", source, docs, chunks),
					olu.w,
				)
			})
		}()
	}, olu.w)
}

// showListDocumentsDialog displays all indexed documents.
func (olu *OrcoLLMUi) showListDocumentsDialog() {
	if olu.localRAG == nil {
		dialog.ShowInformation("List documents", "RAG server not configured.", olu.w)
		return
	}

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	titles, err := olu.localRAG.ListDocuments(ctx, nil)
	if err != nil {
		dialog.ShowError(fmt.Errorf("failed to list documents: %w", err), olu.w)
		return
	}

	if len(titles) == 0 {
		dialog.ShowInformation("List documents", "No documents indexed.", olu.w)
		return
	}

	// Build rows data
	rowData := make([][]string, len(titles))
	for i, t := range titles {
		tagStr := ""
		if t.Metadata != nil && len(t.Metadata.Tags) > 0 {
			tagStr = strings.Join(t.Metadata.Tags, ", ")
		}
		rowData[i] = []string{t.Source, tagStr}
	}

	numRows := len(rowData)

	// Use Fyne v2 Table API with explicit column widths
	table := widget.NewTable(
		func() (int, int) { return numRows, 2 },
		func() fyne.CanvasObject {
			label := widget.NewLabel("")
			label.Truncation = fyne.TextTruncateEllipsis
			return label
		},
		func(id widget.TableCellID, co fyne.CanvasObject) {
			label := co.(*widget.Label)
			if id.Row >= 0 && id.Row < numRows && id.Col >= 0 && id.Col < 2 {
				label.Text = rowData[id.Row][id.Col]
			}
		},
	)
	table.SetColumnWidth(0, 400) // Source
	table.SetColumnWidth(1, 200) // Tags

	header := container.NewHBox(
		widget.NewLabelWithStyle("Source", fyne.TextAlignLeading, fyne.TextStyle{Bold: true}),
		widget.NewLabelWithStyle("Tags", fyne.TextAlignLeading, fyne.TextStyle{Bold: true}),
	)

	content := container.NewBorder(header, nil, nil, nil, container.NewScroll(table))

	d := dialog.NewCustomConfirm("Indexed Documents", "Close", "Cancel", content, func(b bool) {}, olu.w)
	d.Resize(fyne.NewSize(650, 400))
	d.Show()
}

// showDeleteDocumentDialog shows a list of documents and allows the user to delete one.
func (olu *OrcoLLMUi) showDeleteDocumentDialog() {
	if olu.localRAG == nil {
		dialog.ShowInformation("Delete document", "RAG server not configured.", olu.w)
		return
	}

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	titles, err := olu.localRAG.ListDocuments(ctx, nil)
	if err != nil {
		dialog.ShowError(fmt.Errorf("failed to list documents: %w", err), olu.w)
		return
	}

	if len(titles) == 0 {
		dialog.ShowInformation("Delete document", "No documents indexed.", olu.w)
		return
	}

	// Build options for radio group
	options := make([]string, len(titles))
	for i, t := range titles {
		options[i] = fmt.Sprintf("%s (%s)", t.Source, t.ID)
	}

	var selectedIdx int
	radioGroup := widget.NewRadioGroup(options, func(s string) {
		for i, opt := range options {
			if opt == s {
				selectedIdx = i
				break
			}
		}
	})

	content := container.NewVBox(
		widget.NewLabel("Select a document to delete:"),
		container.NewScroll(radioGroup),
	)

	dialog.ShowCustomConfirm("Delete document", "Delete", "Cancel", content, func(confirmed bool) {
		if !confirmed {
			return
		}

		if selectedIdx < 0 || selectedIdx >= len(titles) {
			dialog.ShowError(fmt.Errorf("no document selected"), olu.w)
			return
		}

		docID := titles[selectedIdx].ID
		err := olu.localRAG.DeleteDocument(ctx, docID)
		if err != nil {
			dialog.ShowError(fmt.Errorf("failed to delete document: %w", err), olu.w)
			return
		}

		chunks, docs, _ := olu.localRAG.Count(ctx)
		dialog.ShowInformation(
			"Document deleted",
			fmt.Sprintf("Document deleted successfully.\nTotal: %d documents, %d chunks", docs, chunks),
			olu.w,
		)
	}, olu.w)
}

// showRemoteListDocumentsDialog displays all indexed documents on the remote RAG server.
func (olu *OrcoLLMUi) showRemoteListDocumentsDialog() {
	if olu.remoteRAG == nil {
		dialog.ShowInformation("List documents", "Remote RAG server not configured.", olu.w)
		return
	}

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	titles, err := olu.remoteRAG.ListDocuments(ctx, nil)
	if err != nil {
		dialog.ShowError(fmt.Errorf("failed to list documents: %w", err), olu.w)
		return
	}

	if len(titles) == 0 {
		dialog.ShowInformation("List documents", "No documents indexed.", olu.w)
		return
	}

	// Build rows data
	rowData := make([][]string, len(titles))
	for i, t := range titles {
		tagStr := ""
		if t.Metadata != nil && len(t.Metadata.Tags) > 0 {
			tagStr = strings.Join(t.Metadata.Tags, ", ")
		}
		rowData[i] = []string{t.Source, tagStr}
	}

	numRows := len(rowData)

	table := widget.NewTable(
		func() (int, int) { return numRows, 2 },
		func() fyne.CanvasObject {
			label := widget.NewLabel("")
			label.Truncation = fyne.TextTruncateEllipsis
			return label
		},
		func(id widget.TableCellID, co fyne.CanvasObject) {
			label := co.(*widget.Label)
			if id.Row >= 0 && id.Row < numRows && id.Col >= 0 && id.Col < 2 {
				label.Text = rowData[id.Row][id.Col]
			}
		},
	)
	table.SetColumnWidth(0, 400)
	table.SetColumnWidth(1, 200)

	header := container.NewHBox(
		widget.NewLabelWithStyle("Source", fyne.TextAlignLeading, fyne.TextStyle{Bold: true}),
		widget.NewLabelWithStyle("Tags", fyne.TextAlignLeading, fyne.TextStyle{Bold: true}),
	)

	content := container.NewBorder(header, nil, nil, nil, container.NewScroll(table))

	d := dialog.NewCustomConfirm("Remote Indexed Documents", "Close", "Cancel", content, func(b bool) {}, olu.w)
	d.Resize(fyne.NewSize(650, 400))
	d.Show()
}

// showRemoteDeleteDocumentDialog shows a list of documents on the remote RAG server and allows deletion.
func (olu *OrcoLLMUi) showRemoteDeleteDocumentDialog() {
	if olu.remoteRAG == nil {
		dialog.ShowInformation("Delete document", "Remote RAG server not configured.", olu.w)
		return
	}

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	titles, err := olu.remoteRAG.ListDocuments(ctx, nil)
	if err != nil {
		dialog.ShowError(fmt.Errorf("failed to list documents: %w", err), olu.w)
		return
	}

	if len(titles) == 0 {
		dialog.ShowInformation("Delete document", "No documents indexed.", olu.w)
		return
	}

	// Build options for radio group and store doc IDs
	type docInfo struct {
		id     string
		source string
	}
	var docs []docInfo
	options := make([]string, len(titles))
	for i, t := range titles {
		docs = append(docs, docInfo{id: t.ID, source: t.Source})
		options[i] = fmt.Sprintf("%s (%s)", t.Source, t.ID)
	}

	if len(options) == 0 {
		dialog.ShowInformation("Delete document", "No documents indexed.", olu.w)
		return
	}

	var selectedIdx int
	radioGroup := widget.NewRadioGroup(options, func(s string) {
		for i, opt := range options {
			if opt == s {
				selectedIdx = i
				break
			}
		}
	})

	content := container.NewVBox(
		widget.NewLabel("Select a document to delete:"),
		container.NewScroll(radioGroup),
	)

	dialog.ShowCustomConfirm("Delete document (Remote)", "Delete", "Cancel", content, func(confirmed bool) {
		if !confirmed {
			return
		}

		if selectedIdx < 0 || selectedIdx >= len(docs) {
			dialog.ShowError(fmt.Errorf("no document selected"), olu.w)
			return
		}

		docCtx, docCancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer docCancel()

		err := olu.remoteRAG.DeleteDocument(docCtx, docs[selectedIdx].id)
		if err != nil {
			dialog.ShowError(fmt.Errorf("failed to delete document: %w", err), olu.w)
			return
		}

		chunksCtx, chunksCancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer chunksCancel()
		chunks, docsCount, _ := olu.remoteRAG.Count(chunksCtx)
		dialog.ShowInformation(
			"Document deleted",
			fmt.Sprintf("Document deleted successfully.\nTotal: %d documents, %d chunks", docsCount, chunks),
			olu.w,
		)
	}, olu.w)
}
