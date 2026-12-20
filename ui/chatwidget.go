// orcollm - Go LLM orchestration library for OpenAI-compatible APIs.
// Copyright (c) 2026 Carlo Seghi (https://github.com/acs48)
// SPDX-License-Identifier: MIT
// Project: https://github.com/acs48/orcollm
// Licensed under the MIT License; see the LICENSE file for details.

package orcollmui

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"strconv"
	"strings"
	"sync"
	"time"

	"fyne.io/fyne/v2"
	"fyne.io/fyne/v2/container"
	"fyne.io/fyne/v2/dialog"
	"fyne.io/fyne/v2/theme"
	"fyne.io/fyne/v2/widget"
	"github.com/acs48/orcollm"
	"github.com/acs48/wesktop"
	"github.com/acs48/wesktop/markdownrenderer"
)

// clipboardEnabled returns true if clipboard operations are supported.
// On WASM, clipboard access may be blocked in non-secure contexts.
func clipboardEnabled() bool {
	return wesktop.IsClipboardAvailable()
}

type ChatWidget struct {
	widget.BaseWidget

	agent *orcollm.Agent

	window fyne.Window

	mainContainer *wesktop.SideBar
	chatHistory   *fyne.Container
	chatScroll    *container.Scroll
	userEdit      *widget.Entry
	sendButton    *widget.Button
	cancelButton  *widget.Button
	retryButton   *widget.Button

	contextLbl *wesktop.SizableLabel
	timingsLbl *wesktop.SizableLabel

	extraWidgetsContent *fyne.Container

	workflowStack []*fyne.Container // Stack for nested workflows

	streamedAssistantMsg *orcollm.AssistantMessage
	streamedReasoning    *widget.RichText
	streamedContent      *widget.RichText

	ctx           context.Context
	cancelLLMTask context.CancelFunc

	addBoxComplete    chan struct{}
	lastTimingsUpdate time.Time // Throttle for addTimings UI updates

	msgMu sync.Mutex
}

func NewChatWidget(agent *orcollm.Agent, w fyne.Window) *ChatWidget {
	cw := &ChatWidget{
		window: w,

		chatHistory: container.NewVBox(),
		userEdit:    widget.NewEntry(),

		agent: agent,

		ctx:           nil,
		cancelLLMTask: nil,

		addBoxComplete: make(chan struct{}, 1),
	}
	cw.ExtendBaseWidget(cw)

	agent.SetReturnProgress(true)
	agent.SetTimingsPerToken(true)

	agent.Logger.OnEvent = cw.parseEvent
	cw.addBoxComplete <- struct{}{} // green semaphore to start rendering messages

	//selfWriter := orcollm.NewWriterStream(cw)

	//cw.thinkingRT.Scroll = fyne.ScrollVerticalOnly
	//cw.thinkingRT.Wrapping = fyne.TextWrapWord

	cw.userEdit.MultiLine = true
	cw.userEdit.Scroll = container.ScrollVerticalOnly
	cw.userEdit.SetPlaceHolder("enter your prompt")
	cw.userEdit.Wrapping = fyne.TextWrapWord
	cw.userEdit.Refresh()

	cw.userEdit.OnChanged = func(s string) {
		if len(s) > 2 {
			s = strings.TrimRight(s, " \t")
			if s[len(s)-2:] == "\n\n" {
				cw.send(strings.Trim(s, " \n\r\t"))
			}
		}
	}

	cw.sendButton = widget.NewButton("Send", func() {
		if tx := cw.userEdit.Text; tx != "" {
			cw.send(strings.Trim(tx, " \n\r\t"))
		}
	})

	cw.cancelButton = widget.NewButton("Cancel", func() {
		if cw.cancelLLMTask != nil {
			cw.cancelLLMTask()
		}
	})
	cw.cancelButton.Hide()

	cw.retryButton = widget.NewButton("Retry", func() {
		lastMessage := agent.GetLastMessage()

		for lastMessage.GetRole() == "assistant" || lastMessage.GetRole() == "tool" {
			agent.DeleteLastMessage()
			lastMessage = agent.GetLastMessage()
		}

		if lastMessage.GetRole() == "user" {
			agent.DeleteLastMessage()
			cw.userEdit.SetText(lastMessage.GetContent()[0].Text)
			cw.retryButton.Hide()
			cw.sendButton.Show()
			cw.userEdit.Enable()
		}
	})
	cw.retryButton.Hide()

	cw.contextLbl = wesktop.NewSizableLabel(fmt.Sprintf("Context (used/tot): 0/%d", agent.ContextWindow), 17, false, true, theme.Color(theme.ColorNameForeground), theme.Color(theme.ColorNameBackground), true, fyne.TextStyle{}, w.Canvas())
	cw.timingsLbl = wesktop.NewSizableLabel("Prompt: 0; Generation: 0; (tok/s, prompt/gen): 0/0", 17, false, true, theme.Color(theme.ColorNameForeground), theme.Color(theme.ColorNameBackground), true, fyne.TextStyle{}, w.Canvas())

	tokenBar := container.New(
		&wesktop.EquallySpacedPaddedHBox{},
		cw.contextLbl,
		cw.timingsLbl,
	)

	editContainer := container.New(&wesktop.ExpandingFirstPaddedVBox{}, cw.userEdit, cw.sendButton, cw.cancelButton, cw.retryButton, tokenBar)

	cw.chatScroll = container.NewVScroll(cw.chatHistory)

	chatMW := wesktop.NewMiniWidget("CHAT", true, 20, cw.chatScroll, false, false, nil, false, nil, false, nil, nil, false, nil, nil, w.Canvas())
	//thnkMW := wesktop.NewMiniWidget("LAST MESSAGE...", true, 20, cw.thinkingRT, false, true, nil, false, nil, false, nil, nil, false, nil, nil, w.Canvas())
	editMW := wesktop.NewMiniWidget("USER", true, 20, editContainer, false, false, nil, false, nil, false, nil, nil, false, nil, nil, w.Canvas())

	cw.mainContainer = wesktop.NewSideBar(chatMW /*thnkMW, */, editMW)
	cw.mainContainer.EnableMoveWidget(false)

	agent.LogAllMessages()
	return cw
}

func (cw *ChatWidget) send(tx string) {

	cw.extraWidgetsContent = container.New(&wesktop.EquallySpacedUnpaddedHBox{})

	fyne.Do(
		func() {
			cw.userEdit.SetText("")
			cw.sendButton.Hide()
			cw.cancelButton.Show()
			cw.userEdit.Disable()
		},
	)

	go func() {
		cw.ctx, cw.cancelLLMTask = context.WithCancel(context.Background())

		_, err := cw.agent.SendUserMessage(
			strings.Trim(tx, " \n\r\t"),
			func(chunk *orcollm.StreamChunk, accumulated *orcollm.AssistantMessage, err error) {
				if cw.streamedAssistantMsg != accumulated {
					cw.streamedAssistantMsg = accumulated
					fyne.Do(
						func() {
							cw.addAssistantMessage(accumulated)
						},
					)
				}
			},
			cw.ctx,
		)

		if err != nil {
			fyne.Do(cw.retryButton.Show)
			fyne.Do(cw.cancelButton.Hide)
			fyne.Do(func() { cw.addError(err) })
		} else {
			fyne.Do(cw.sendButton.Show)
			fyne.Do(cw.cancelButton.Hide)
			fyne.Do(cw.userEdit.Enable)
		}
		if cw.cancelLLMTask != nil {
			cw.cancelLLMTask()
		}
		cw.cancelLLMTask = nil
		cw.ctx = nil
	}()

}

// GetAgent returns the current session agent (for UI tool toggling).
func (cw *ChatWidget) GetAgent() *orcollm.Agent {
	return cw.agent
}

func (cw *ChatWidget) SetAgent(agent *orcollm.Agent) {
	// Cancel any running LLM task
	if cw.cancelLLMTask != nil {
		cw.cancelLLMTask()
		cw.cancelLLMTask = nil
		cw.ctx = nil
	}

	// Replace the agent
	cw.agent = agent

	// Rebind the event logger to the new agent
	agent.SetReturnProgress(true)
	agent.SetTimingsPerToken(true)
	agent.Logger.OnEvent = cw.parseEvent

	// Update the context label with new agent's context window
	cw.contextLbl.SetText(fmt.Sprintf("Context (used/tot): 0/%d", agent.ContextWindow))

	// Clear the chat history and rebuild with new agent's messages
	cw.chatHistory.RemoveAll()
	cw.streamedAssistantMsg = nil

	// Log all messages from the new agent
	go agent.LogAllMessages()

	// Refresh the UI
	cw.chatScroll.Refresh()
	cw.Refresh()
}

func (cw *ChatWidget) CreateRenderer() fyne.WidgetRenderer {
	return widget.NewSimpleRenderer(cw.mainContainer)
}

// getCurrentContainer returns the current container for adding messages.
// For workflow context, returns the top of the workflow stack.
// Otherwise, returns the main chat history.
func (cw *ChatWidget) getCurrentContainer() *fyne.Container {
	if len(cw.workflowStack) > 0 {
		return cw.workflowStack[len(cw.workflowStack)-1]
	}
	return cw.chatHistory
}

func (cw *ChatWidget) parseEvent(ctx orcollm.EventContext, data any, history orcollm.MessageHistory) {
	<-cw.addBoxComplete // drain channel

	switch ctx.EventType {
	case orcollm.EventTypeSystemMessage:
		cw.addSystemMessage(data.(*orcollm.SystemMessage))

	case orcollm.EventTypeUserMessage:
		cw.addUserMessage(data.(*orcollm.UserMessage), history)

	case orcollm.EventTypeAssistantMessage:
		fullAssistantMessage := data.(*orcollm.AssistantMessage)
		messageSnapshot := fullAssistantMessage.Snapshot()

		if cw.streamedAssistantMsg != fullAssistantMessage {
			// need to show - already shown by streaming
			cw.addAssistantMessage(fullAssistantMessage)
		} // else no need to show - already shown by streaming

		// always show tool calls separately
		fyne.Do(func() {
			cw.contextLbl.SetText(fmt.Sprintf("Context (used/tot): %d/%d", cw.agent.TotalTokens, cw.agent.ContextWindow))
		})

		for _, tc := range messageSnapshot.ToolCalls {
			cw.addToolCallMessage(tc)
		}

	case orcollm.EventTypeToolMessage:
		cw.addToolResultMessage(data.(*orcollm.ToolMessage))

	case orcollm.EventTypeWorkflowStart:
		// Create new container for this workflow and push onto stack
		workflowContainer := container.NewVBox()
		cw.workflowStack = append(cw.workflowStack, workflowContainer)
		cw.addWorkflowMessage(ctx.WorkflowName, workflowContainer)
	case orcollm.EventTypeWorkflowEnd:
		// Pop from stack
		if len(cw.workflowStack) > 0 {
			cw.workflowStack = cw.workflowStack[:len(cw.workflowStack)-1]
		}

	case orcollm.EventTypeError:
		cw.addErrorMessage(data.(error))

	case orcollm.EventTypeTimings:
		cw.addTimings(data.(*orcollm.Timings))

	}
	cw.addBoxComplete <- struct{}{} // signal you can process the next item only when perevious was completed

}

func (cw *ChatWidget) addTimings(t *orcollm.Timings) {
	if time.Since(cw.lastTimingsUpdate) < time.Second {
		return
	}
	cw.lastTimingsUpdate = time.Now()

	var b strings.Builder
	b.Grow(80)
	b.WriteString("Prompt: ")
	b.WriteString(strconv.Itoa(int(math.Round(t.PromptMS / t.PromptPerTokenMS))))
	b.WriteString("; Pred: ")
	b.WriteString(strconv.Itoa(int(math.Round(t.PredictedMS / t.PredictedPerTokenMS))))
	b.WriteString("; (tok/s, prompt/gen): ")
	b.WriteString(strconv.FormatFloat(t.PromptPerSecond, 'f', 2, 64))
	b.WriteString("/")
	b.WriteString(strconv.FormatFloat(t.PredictedPerSecond, 'f', 2, 64))

	fyne.Do(func() {
		cw.timingsLbl.SetText(b.String())
	})
}

func (cw *ChatWidget) addError(e error) {

	cw.msgMu.Lock()
	defer cw.msgMu.Unlock()

	miniWidgetContent := widget.NewRichTextWithText(e.Error())
	miniWidgetContent.Scroll = container.ScrollNone
	miniWidgetContent.Wrapping = fyne.TextWrapWord

	miniWidget := wesktop.NewMiniWidget("Error: "+e.Error(), true, 20, miniWidgetContent, true, true, nil, false, nil, false, nil, nil, false, nil, nil, cw.window.Canvas())
	miniWidget.Minimize(true)

	miniWidgetContainer := container.NewStack(miniWidget)

	myContainer := cw.chatHistory
	fyne.Do(func() {
		myContainer.Add(miniWidgetContainer)
	})
}

func (cw *ChatWidget) addErrorMessage(e error) {
	cw.msgMu.Lock()
	defer cw.msgMu.Unlock()

	miniWidgetContent := widget.NewRichTextWithText(e.Error())
	miniWidgetContent.Scroll = container.ScrollNone
	miniWidgetContent.Wrapping = fyne.TextWrapWord

	miniWidget := wesktop.NewMiniWidget("Error: "+e.Error(), true, 20, miniWidgetContent, true, true, nil, false, nil, false, nil, nil, false, nil, nil, cw.window.Canvas())
	miniWidget.Minimize(true)

	miniWidgetContainer := container.NewStack(miniWidget)

	myContainer := cw.getCurrentContainer()
	fyne.Do(func() {
		myContainer.Add(miniWidgetContainer)
	})
}

func (cw *ChatWidget) addWorkflowMessage(workflowName string, workflowContainer *fyne.Container) {
	cw.msgMu.Lock()
	defer cw.msgMu.Unlock()

	miniWidget := wesktop.NewMiniWidget("Workflow: "+workflowName, true, 20, workflowContainer, true, true, nil, false, nil, false, nil, nil, false, nil, nil, cw.window.Canvas())
	miniWidget.Minimize(true)

	miniWidgetContainer := container.New(
		&wesktop.GridWithSizedColumns{Cols: 3, RelativeSizes: []float32{10, 80, 10}},
		widget.NewLabel(""), miniWidget, widget.NewLabel(""),
	)

	myContainer := cw.chatHistory
	fyne.Do(func() {
		myContainer.Add(miniWidgetContainer)
	})
}

func (cw *ChatWidget) addLogMessage(m string) {
	cw.msgMu.Lock()
	defer cw.msgMu.Unlock()

	miniWidgetContent := widget.NewLabel(m)
	miniWidgetContent.Wrapping = fyne.TextWrapWord

	copyContentAction :=
		wesktop.NewActionItem("Copy", "Copy assistant message", true, clipboardEnabled(), []fyne.Resource{theme.ContentCopyIcon()}, false, false, false, 0, func(i int) {
			if clipboardEnabled() {
				fyne.CurrentApp().Clipboard().SetContent(m)
			} else {
				dialog.NewInformation("Clipboard Unavailable", "Clipboard access is not available in this context. Please use HTTPS or localhost.", cw.window).Show()
			}
		}, nil)
	miniWidgetMenu := wesktop.NewActionableMenu2(copyContentAction).Menu

	miniWidget := wesktop.NewMiniWidget("Log: "+m, true, 20, miniWidgetContent, true, true, nil, false, nil, false, nil, nil, true, func(co fyne.CanvasObject) {
		sPopup := widget.NewPopUpMenu(miniWidgetMenu, cw.window.Canvas())
		sPopup.ShowAtRelativePosition(fyne.NewPos(0, co.Size().Height), co)
	}, nil, cw.window.Canvas())
	miniWidget.Minimize(true)

	myContainer := cw.getCurrentContainer()
	fyne.Do(func() {
		myContainer.Add(miniWidget)
	})

}

func (cw *ChatWidget) addSystemMessage(m *orcollm.SystemMessage) {
	cw.msgMu.Lock()
	defer cw.msgMu.Unlock()

	miniWidgetContent := widget.NewRichTextFromMarkdown(m.Content)
	miniWidgetContent.Scroll = container.ScrollNone
	miniWidgetContent.Wrapping = fyne.TextWrapWord

	copyContentAction :=
		wesktop.NewActionItem("Copy", "Copy system message", true, clipboardEnabled(), []fyne.Resource{theme.ContentCopyIcon()}, false, false, false, 0, func(i int) {
			if clipboardEnabled() {
				fyne.CurrentApp().Clipboard().SetContent(m.Content)
			} else {
				dialog.NewInformation("Clipboard Unavailable", "Clipboard access is not available in this context. Please use HTTPS or localhost.", cw.window).Show()
			}
		}, nil)
	miniWidgetMenu := wesktop.NewActionableMenu2(copyContentAction).Menu

	miniWidget := wesktop.NewMiniWidget("System: "+m.Content, true, 20, miniWidgetContent, true, true, nil, false, nil, false, nil, nil, true, func(co fyne.CanvasObject) {
		sPopup := widget.NewPopUpMenu(miniWidgetMenu, cw.window.Canvas())
		sPopup.ShowAtRelativePosition(fyne.NewPos(0, co.Size().Height), co)
	}, nil, cw.window.Canvas())
	miniWidget.Minimize(true)

	miniWidgetContainer := container.New(
		&wesktop.GridWithSizedColumns{Cols: 3, RelativeSizes: []float32{5, 90, 5}},
		widget.NewLabel(""), miniWidget, widget.NewLabel(""),
	)

	myContainer := cw.getCurrentContainer()
	fyne.Do(func() {
		myContainer.Add(miniWidgetContainer)
	})
}

func (cw *ChatWidget) addUserMessage(m *orcollm.UserMessage, history orcollm.MessageHistory) {
	cw.msgMu.Lock()
	defer cw.msgMu.Unlock()

	cont := m.GetContentText()

	miniWidgetContent := markdownrenderer.NewMarkdownContainer(cont, cw.window)

	singleline := strings.ReplaceAll(cont, "\n", "\t")

	copyContentAction :=
		wesktop.NewActionItem("Copy", "Copy assistant message", true, false, []fyne.Resource{theme.ContentCopyIcon()}, false, false, false, 0, func(i int) {
			if clipboardEnabled() {
				fyne.CurrentApp().Clipboard().SetContent(cont)
			} else {
				dialog.NewInformation("Clipboard Unavailable", "Clipboard access is not available in this context. Please use HTTPS or localhost.", cw.window).Show()
			}
		}, nil)

	restoreHistoryAction :=
		wesktop.NewActionItem("Restore", "Restore conversation at this point", true, false, []fyne.Resource{theme.NavigateBackIcon()}, false, false, false, 0, func(i int) {
			if cw.cancelLLMTask != nil {
				cw.cancelLLMTask()
			}

			myContainer := cw.getCurrentContainer() // root container

			previousObjects := myContainer.Objects
			previousWrapper := wesktop.NewMiniWidget("Conversation before restore", true, 20, container.NewVBox(previousObjects...), true, true, nil, false, nil, false, nil, nil, false, nil, nil, cw.window.Canvas())
			previousWrapper.Minimize(true)

			myContainer.RemoveAll()
			myContainer.Add(
				container.New(
					&wesktop.GridWithSizedColumns{Cols: 3, RelativeSizes: []float32{3, 94, 3}},
					widget.NewLabel(""),
					previousWrapper,
					widget.NewLabel(""),
				),
			)

			cw.sendButton.Show()
			cw.cancelButton.Hide()
			cw.retryButton.Hide()
			cw.userEdit.Disable()
			cw.sendButton.Disable()

			toRestore := history
			if len(toRestore) > 1 {
				if toRestore[len(toRestore)-1].GetRole() == "user" {
					usrMsg := toRestore[len(toRestore)-1]
					toRestore = toRestore[:len(toRestore)-1]
					if len(usrMsg.GetContent()) > 0 {
						content := usrMsg.GetContent()[0].Text
						cw.userEdit.SetText(content)
					}
				}
			}

			go func() {
				cw.ctx, cw.cancelLLMTask = context.WithCancel(context.Background())

				fyne.Do(
					func() {
						cw.addLogMessage("Restoring chat to recovery point")
					},
				)

				_, err := cw.agent.RestoreFromBackup(
					toRestore,
					func(chunk *orcollm.StreamChunk, accumulated *orcollm.AssistantMessage, err error) {
						if cw.streamedAssistantMsg != accumulated {
							cw.streamedAssistantMsg = accumulated
							fyne.Do(
								func() {
									cw.addAssistantMessage(accumulated)
								},
							)
						}
					},
					cw.ctx,
				)

				if err != nil {
					fyne.Do(func() { cw.addError(err) })
				}
				fyne.Do(cw.sendButton.Show)
				fyne.Do(cw.sendButton.Enable)
				fyne.Do(cw.userEdit.Enable)
				fyne.Do(cw.cancelButton.Hide)
				fyne.Do(cw.retryButton.Hide)

				if cw.cancelLLMTask != nil {
					cw.cancelLLMTask()
				}
				cw.cancelLLMTask = nil
				cw.ctx = nil
			}()

		}, nil)
	miniWidgetMenu := wesktop.NewActionableMenu2(copyContentAction, restoreHistoryAction).Menu

	miniWidget := wesktop.NewMiniWidget("User: "+singleline, true, 20, miniWidgetContent, true, true, nil, false, nil, false, nil, nil, true, func(co fyne.CanvasObject) {
		sPopup := widget.NewPopUpMenu(miniWidgetMenu, cw.window.Canvas())
		sPopup.ShowAtRelativePosition(fyne.NewPos(0, co.Size().Height), co)
	}, nil, cw.window.Canvas())
	miniWidget.Minimize(true)

	miniWidget.OnMinimize = func(maximized bool) {
		if !maximized {
			miniWidget.SetHeader("User: " + singleline)
		} else {
			miniWidget.SetHeader("User")
		}
	}

	miniWidgetContainer := container.New(
		&wesktop.GridWithSizedColumns{Cols: 3, RelativeSizes: []float32{15, 80, 5}},
		widget.NewLabel(""), miniWidget, widget.NewLabel(""),
	)

	myContainer := cw.getCurrentContainer()
	fyne.Do(func() {
		myContainer.Add(miniWidgetContainer)
	})
}

func (cw *ChatWidget) addAssistantMessage(m *orcollm.AssistantMessage) {
	cw.msgMu.Lock()
	defer cw.msgMu.Unlock()

	ms := m.Snapshot()

	reasoningText := ms.Reasoning
	if reasoningText == "" {
		reasoningText = ms.Thought
	}
	contentText := ms.Content

	reasoningLabel := widget.NewLabel(reasoningText)
	reasoningLabel.Wrapping = fyne.TextWrapWord
	reasoningLabel.Selectable = true
	fyne.Do(reasoningLabel.Refresh)

	miniWidgetReasoning := wesktop.NewMiniWidget("Reasoning", true, 20, reasoningLabel, false, true, nil, false, nil, false, nil, nil, false, nil, nil, cw.window.Canvas())
	miniWidgetReasoning.Minimize(true)

	// contentContainer holds the streaming content, will be replaced with proper markdown rendering when done
	contentContainer := container.NewVBox()
	contentLabel := widget.NewLabel(contentText)
	contentLabel.Wrapping = fyne.TextWrapWord
	contentLabel.Selectable = true
	contentContainer.Add(contentLabel)

	timingsLabel := wesktop.NewSizableLabel("", 17, false, false, theme.Color(theme.ColorNameForeground), theme.Color(theme.ColorNameBackground), true, fyne.TextStyle{}, cw.window.Canvas())

	copyContentAction :=
		wesktop.NewActionItem("Copy", "Copy assistant message", true, false, []fyne.Resource{theme.ContentCopyIcon()}, false, false, false, 0, func(i int) {
			if clipboardEnabled() {
				fyne.CurrentApp().Clipboard().SetContent(contentText)
			} else {
				dialog.NewInformation("Clipboard Unavailable", "Clipboard access is not available in this context. Please use HTTPS or localhost.", cw.window).Show()
			}
		}, nil)

	copyRawContentAction :=
		wesktop.NewActionItem("Copy markdown", "Copy assistant message (raw markdown code)", true, false, []fyne.Resource{theme.ContentCopyIcon()}, false, false, false, 0, func(i int) {
			if clipboardEnabled() {
				fyne.CurrentApp().Clipboard().SetContent(contentText)
			} else {
				dialog.NewInformation("Clipboard Unavailable", "Clipboard access is not available in this context. Please use HTTPS or localhost.", cw.window).Show()
			}
		}, nil)

	copyReasoningAction :=
		wesktop.NewActionItem("Copy reasoning", "Copy reasoning", true, false, []fyne.Resource{theme.ContentCopyIcon()}, false, false, false, 0, func(i int) {
			if clipboardEnabled() {
				fyne.CurrentApp().Clipboard().SetContent(reasoningLabel.Text)
			} else {
				dialog.NewInformation("Clipboard Unavailable", "Clipboard access is not available in this context. Please use HTTPS or localhost.", cw.window).Show()
			}
		}, nil)

	redrawContentAction :=
		wesktop.NewActionItem("Format content", "Format content", true, false, []fyne.Resource{theme.ContentCopyIcon()}, false, false, false, 0, func(i int) {
			contentContainer.RemoveAll()
			mdContainer := markdownrenderer.NewMarkdownContainer(ms.Content, cw.window)
			contentContainer.Add(mdContainer)
		}, nil)
	miniWidgetMenu := wesktop.NewActionableMenu2(copyContentAction, copyRawContentAction, copyReasoningAction, redrawContentAction).Menu

	miniWidget := wesktop.NewMiniWidget("Assistant", true, 20, container.NewVBox(miniWidgetReasoning, contentContainer, timingsLabel), true, true, nil, false, nil, false, nil, nil, true, func(co fyne.CanvasObject) {
		sPopup := widget.NewPopUpMenu(miniWidgetMenu, cw.window.Canvas())
		sPopup.ShowAtRelativePosition(fyne.NewPos(0, co.Size().Height), co)
	}, nil, cw.window.Canvas())
	miniWidget.Minimize(false)

	if reasoningText == "" {
		miniWidgetReasoning.Hide()
	} else {
		miniWidgetReasoning.Show()
	}

	if contentText == "" {
		contentContainer.Hide()
	} else {
		contentContainer.Show()
	}

	miniWidget.OnMinimize = func(maximized bool) {
		if !maximized {
			if ms.Content == "" {
				miniWidget.SetHeader("Assistant")
			} else {
				var cc string
				if len(ms.Content) > 50 {
					cc = ms.Content[:50]
				} else {
					cc = ms.Content
				}
				cc = strings.ReplaceAll(cc, "\n", "-")
				cc = strings.ReplaceAll(cc, "\r", "-")
				cc = strings.ReplaceAll(cc, "\t", "-")
				miniWidget.SetHeader("Assistant: " + cc)
			}
		} else {
			miniWidget.SetHeader("Assistant")
		}
	}

	miniWidgetContainer := container.New(
		&wesktop.GridWithSizedColumns{Cols: 3, RelativeSizes: []float32{5, 80, 15}},
		widget.NewLabel(""), miniWidget, widget.NewLabel(""),
	)

	myContainer := cw.getCurrentContainer()
	fyne.Do(func() {
		myContainer.Add(miniWidgetContainer)
	})

	var lastContent, lastReasoning, lastThought string
	var timingsBuilder strings.Builder

	processStreamedSnapshot := func(last bool) {
		if lastReasoning != ms.Reasoning {
			if ms.Reasoning != "" {
				fyne.Do(func() {
					miniWidgetReasoning.Show()
					reasoningLabel.SetText(ms.Reasoning)
					if len(ms.Reasoning) > 50 && len(lastReasoning) > 50 {
						cc := ms.Reasoning[:50]
						cc = strings.ReplaceAll(cc, "\n", "-")
						cc = strings.ReplaceAll(cc, "\r", "-")
						cc = strings.ReplaceAll(cc, "\t", "-")
						miniWidgetReasoning.SetHeader("Reasoning: " + cc)
					} else {
						miniWidgetReasoning.SetHeader("Reasoning: " + ms.Reasoning)
					}
				})
			}
			lastReasoning = ms.Reasoning
		}

		if lastThought != ms.Thought {
			if ms.Thought != "" {
				fyne.Do(func() {

					miniWidgetReasoning.Show()
					reasoningLabel.SetText(ms.Thought)
					miniWidgetReasoning.SetHeader("Reasoning: " + ms.Thought)

				})
			}
			lastThought = ms.Thought
		}

		if lastContent != ms.Content {
			if ms.Content != "" {
				fyne.Do(func() {
					contentContainer.Show()
					if last {
						// Streaming complete - replace with proper markdown rendering (supports tables)
						contentContainer.RemoveAll()
						mdContainer := markdownrenderer.NewMarkdownContainer(ms.Content, cw.window)
						contentContainer.Add(mdContainer)
					} else {
						// During streaming - show as plain text (will be replaced when done)
						contentLabel.SetText(ms.Content)
					}
					miniWidget.OnMinimize(!miniWidget.IsMinimized())
				})
			}
			lastContent = ms.Content
		}

		timingsBuilder.Reset()
		timingsBuilder.Grow(80)
		timingsBuilder.WriteString("Prompt: ")
		timingsBuilder.WriteString(strconv.Itoa(int(math.Round(ms.Timings.PromptMS / ms.Timings.PromptPerTokenMS))))
		timingsBuilder.WriteString("; Pred: ")
		timingsBuilder.WriteString(strconv.Itoa(int(math.Round(ms.Timings.PredictedMS / ms.Timings.PredictedPerTokenMS))))
		timingsBuilder.WriteString("; (tok/s, prompt/gen): ")
		timingsBuilder.WriteString(strconv.FormatFloat(ms.Timings.PromptPerSecond, 'f', 2, 64))
		timingsBuilder.WriteString("/")
		timingsBuilder.WriteString(strconv.FormatFloat(ms.Timings.PredictedPerSecond, 'f', 2, 64))

		fyne.Do(func() {
			timingsLabel.SetText(timingsBuilder.String())
		})

	}

	// Goroutine: Poll the streamedAssistantMsg snapshot every 500ms (UI updater)
	go func() {
		ticker := time.NewTicker(500 * time.Millisecond)
		defer ticker.Stop()

		for {
			select {
			case <-m.StreamComplete:
				// Streaming complete — process final snapshot
				ms = m.Snapshot()
				processStreamedSnapshot(true)
				ticker.Stop()
				return

			case <-ticker.C:
				// Periodic poll — process current snapshot
				ms = m.Snapshot()
				processStreamedSnapshot(false)
			}
		}
	}()
}

func (cw *ChatWidget) addToolCallMessage(toolCall orcollm.ToolCall) {
	cw.msgMu.Lock()
	defer cw.msgMu.Unlock()

	miniWidgetContent := widget.NewLabel(toolCall.String())
	miniWidgetContent.Wrapping = fyne.TextWrapWord

	copyContentAction :=
		wesktop.NewActionItem("Copy", "Copy assistant message", true, false, []fyne.Resource{theme.ContentCopyIcon()}, false, false, false, 0, func(i int) {
			if clipboardEnabled() {
				fyne.CurrentApp().Clipboard().SetContent(toolCall.String())
			} else {
				dialog.NewInformation("Clipboard Unavailable", "Clipboard access is not available in this context. Please use HTTPS or localhost.", cw.window).Show()
			}
		}, nil)
	miniWidgetMenu := wesktop.NewActionableMenu2(copyContentAction).Menu

	miniWidget := wesktop.NewMiniWidget("Tool call: "+toolCall.Function.Name, true, 20, miniWidgetContent, true, true, nil, false, nil, false, nil, nil, true, func(co fyne.CanvasObject) {
		sPopup := widget.NewPopUpMenu(miniWidgetMenu, cw.window.Canvas())
		sPopup.ShowAtRelativePosition(fyne.NewPos(0, co.Size().Height), co)
	}, nil, cw.window.Canvas())

	miniWidget.Minimize(true)

	miniWidgetContainer := container.New(
		&wesktop.GridWithSizedColumns{Cols: 3, RelativeSizes: []float32{5, 80, 15}},
		widget.NewLabel(""), miniWidget, widget.NewLabel(""),
	)

	myContainer := cw.getCurrentContainer()
	fyne.Do(func() {
		myContainer.Add(miniWidgetContainer)
	})
}

func (cw *ChatWidget) addToolResultMessage(m *orcollm.ToolMessage) {
	cw.msgMu.Lock()
	defer cw.msgMu.Unlock()
	// Pretty-print tool response JSON
	displayContent := ""
	var prettyJSON bytes.Buffer
	if err := json.Indent(&prettyJSON, []byte(m.Content), "", "  "); err == nil {
		displayContent = prettyJSON.String()
	} else {
		// If not valid JSON, use as-is
		displayContent = m.Content
	}

	if len(displayContent) > 8000 {
		displayContent = displayContent[:8000] + "Content too long, skipping"
	}

	miniWidgetContent := widget.NewLabel(displayContent)
	miniWidgetContent.Wrapping = fyne.TextWrapWord
	miniWidgetContent.Selectable = true

	copyContentAction :=
		wesktop.NewActionItem("Copy", "Copy assistant message", true, false, []fyne.Resource{theme.ContentCopyIcon()}, false, false, false, 0, func(i int) {
			if clipboardEnabled() {
				fyne.CurrentApp().Clipboard().SetContent(m.Content)
			} else {
				dialog.NewInformation("Clipboard Unavailable", "Clipboard access is not available in this context. Please use HTTPS or localhost.", cw.window).Show()
			}
		}, nil)
	miniWidgetMenu := wesktop.NewActionableMenu2(copyContentAction).Menu

	miniWidget := wesktop.NewMiniWidget("Tool Result", true, 20, miniWidgetContent, true, true, nil, false, nil, false, nil, nil, true, func(co fyne.CanvasObject) {
		sPopup := widget.NewPopUpMenu(miniWidgetMenu, cw.window.Canvas())
		sPopup.ShowAtRelativePosition(fyne.NewPos(0, co.Size().Height), co)
	}, nil, cw.window.Canvas())
	miniWidget.Minimize(true)

	miniWidgetContainer := container.New(
		&wesktop.GridWithSizedColumns{Cols: 3, RelativeSizes: []float32{5, 80, 15}},
		widget.NewLabel(""), miniWidget, widget.NewLabel(""),
	)

	myContainer := cw.getCurrentContainer()
	fyne.Do(func() {
		myContainer.Add(miniWidgetContainer)
	})
}

func (cw *ChatWidget) AddExtraWidgetMessage(o fyne.CanvasObject) {
	cw.msgMu.Lock()
	defer cw.msgMu.Unlock()

	if len(cw.extraWidgetsContent.Objects) == 0 {

		miniWidget := wesktop.NewMiniWidget("Extra content", true, 20, container.NewHScroll(cw.extraWidgetsContent), true, true, nil, false, nil, false, nil, nil, false, nil, nil, cw.window.Canvas())
		miniWidget.Minimize(false)

		miniWidgetContainer := container.New(
			&wesktop.GridWithSizedColumns{Cols: 3, RelativeSizes: []float32{5, 90, 5}},
			widget.NewLabel(""), miniWidget, widget.NewLabel(""),
		)

		myContainer := cw.getCurrentContainer()
		fyne.Do(func() {
			myContainer.Add(miniWidgetContainer)
		})

	}
	fyne.Do(func() {
		cw.extraWidgetsContent.Add(o)
	})
}
