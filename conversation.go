// orcollm - Go LLM orchestration library for OpenAI-compatible APIs.
// Copyright (c) 2026 Carlo Seghi (https://github.com/acs48)
// SPDX-License-Identifier: MIT
// Project: https://github.com/acs48/orcollm
// Licensed under the MIT License; see the LICENSE file for details.

package orcollm

import (
	"context"
	"fmt"
	"math"
	"sync"
	"time"

	"github.com/acs48/logutil"
)

// Conversation manages conversation history and communication with LLM
type Conversation struct {
	mu sync.RWMutex // protects Messages field for thread-safe Clone

	ToolRegistry
	WorkflowBase

	client   *Client
	Messages MessageHistory

	Name  string `formgen:"desc=[Agent friendly Name];size=[10];isrequired"`
	Model string `formgen:"desc=[Model];default=[qwen3.6-27b];isrequired"`

	Temperature *float64 `formgen:"desc=[Temperature];min=[0.0];max=[1.0];tab=[Sampling]"`
	TopP        *float64 `formgen:"desc=[top-p (nucleus sampling)];min=[0.1];max=[1.0];tab=[Sampling]"`
	TopK        *int     `formgen:"desc=[top-k sampling];min=[1];max=[100];tab=[Sampling]"`
	MinP        *float64 `formgen:"desc=[min-p (minimum probability threshold)];min=[0.0];max=[1.0];tab=[Sampling]"`

	ReasoningEffort  *string `formgen:"desc=[Reasoning effort (low,medium,high) - OpenAI api only];tab=[Thinking]"`
	EnableReasoning  *bool   `formgen:"desc=[Enable thinking mode - llama.cpp kwarg];tab=[Thinking]"`
	PreserveThinking *bool   `formgen:"desc=[Preserve historical reasoning - llama.cpp kwarg];tab=[Thinking]"`
	ReasoningFormat  string  `formgen:"desc=[Reasoning format (auto,markdown,plain,hidden) - llamacpp];tab=[Thinking]"`

	PresencePenalty   *float64 `formgen:"desc=[presence penalty];min=[-2];max=[2];tab=[Penalties]"`
	FrequencyPenalty  *float64 `formgen:"desc=[frequency penalty];min=[-2];max=[2];tab=[Penalties]"`
	RepetitionPenalty *float64 `formgen:"desc=[repetition penalty (llama.cpp repeat_penalty)];min=[0.1];max=[2.0];tab=[Penalties]"`

	MaxTokens *int     `formgen:"desc=[max generation tokens];default=[-1];tab=[Control]"`
	Stop      []string `formgen:"desc=[stop sequences];tab=[Control]"`
	Seed      *int64   `formgen:"desc=[random seed];tab=[Control]"`

	ToolChoice any `formgen:"desc=[tool choice];default=[auto]"` // "auto", "none", or {"type": "function", "function": {"name": "..."}}

	RequestTimeout  time.Duration `formgen:"desc=[timeout for requests];default=[15m];isrequired;tab=[Timeouts]"`
	ToolsTimeout    time.Duration `formgen:"desc=[timeout for tool calls];default=[15m];isrequired;tab=[Timeouts]"`
	WorkflowTimeout time.Duration `formgen:"desc=[timeout for workflows];default=[15m];isrequired;tab=[Timeouts]"`
	RequestRetries  int           `formgen:"desc=[max retries on fail];default=[10];isrequired;tab=[Timeouts]"`

	StreamOptions StreamOptions

	ContextWindow int `formgen:"desc=[total context window];default=[0]"`

	// Additional llama.cpp sampling parameters
	TopNSigma   *float64         `formgen:"desc=[Top N Sigma sampling (std devs)];tab=[llamacpp]"`
	TypicalP    *float64         `formgen:"desc=[Locally typical sampling];min=[0.0];max=[1.0];tab=[llamacpp]"`
	RepeatLastN *int             `formgen:"desc=[Repeat penalty window (tokens)];min=[0];tab=[llamacpp]"`
	IgnoreEOS   *bool            `formgen:"desc=[Ignore EOS token];tab=[llamacpp]"`
	NKeep       *int             `formgen:"desc=[Tokens to keep during context discard];tab=[llamacpp]"`
	NDiscard    *int             `formgen:"desc=[Tokens to discard on overflow];tab=[llamacpp]"`
	Grammar     *string          `formgen:"desc=[BNF grammar for constrained generation];tab=[llamacpp]"`
	LogitBias   []LogitBiasEntry `formgen:"desc=[Per-token ID bias];tab=[llamacpp]"`
	Mirostat    *int             `formgen:"desc=[Mirostat mode (0=off,1=Mirostat,2=Mirostat V2)];min=[0];max=[2];tab=[llamacpp]"`
	MirostatTau *float64         `formgen:"desc=[Mirostat target perplexity];tab=[llamacpp]"`
	MirostatEta *float64         `formgen:"desc=[Mirostat learning rate];tab=[llamacpp]"`

	// --- llama.cpp WebUI specific parameters ---
	ReturnProgress  *bool `formgen:"desc=[Return progress info];tab=[llamacpp]"`
	TimingsPerToken *bool `formgen:"desc=[Per-token timing info];tab=[llamacpp]"`
	BackendSampling *bool `formgen:"desc=[Backend sampling enabled];tab=[llamacpp]"`

	promptTokens     int
	completionTokens int
	TotalTokens      int

	Timings *Timings

	Logger MessageLogger
}

// NewConversation creates a new conversation with the given model and client
// Stream usage is enabled by default for token statistics.
func NewConversation(model string, client *Client) *Conversation {
	retv := &Conversation{}
	retv.init(model, client) // initialization of conversation, to be called from derived structs
	return retv
}

func (c *Conversation) init(model string, client *Client) {
	logutil.Info(logSign, "orcollm: creating new conversation (model: %s)", model)

	c.client = client
	c.Model = model
	c.Messages = []MessageI{}

	c.WorkflowTimeout = 0 * time.Minute
	c.ToolsTimeout = 0 * time.Minute

	c.RequestTimeout = 0 * time.Minute
	c.RequestRetries = 10

	c.ReasoningFormat = "auto"
	c.StreamOptions = StreamOptions{IncludeUsage: true} // Enabled by default
	c.ToolRegistry = ToolRegistry{
		tools:   make(map[string]ToolHandler),
		defs:    []Tool{},
		enabled: make(map[string]bool),
	}

	if cw, name, e := client.GetLlamaCppProps(); e == nil {
		c.ContextWindow = cw
		c.Model = name
	} else {
		logutil.Debug(logSign, "orcollm: could not auto-detect context window: %v", e)
	}

}

// SetSystemMessage sets the system message for the conversation.
// Returns an error if the system message has already been set (system message must be first).
func (c *Conversation) SetSystemMessage(content string) error {
	c.mu.Lock()
	if len(c.Messages) == 0 {
		msg := NewSystemMessage(content)
		c.Messages = append(c.Messages, msg)
		// Pass raw Messages slice; fireEvent handles DeepCopy internally
		c.mu.Unlock()
		// Run pre-LLM workflows
		if errs := c.RunWorkflows(nil, nil, c); len(errs) > 0 {
			logutil.Warn(logSign, "orcollm: pre-LLM workflow errors: %v", errs)
		}
		c.Logger.fireMessageEvent(EventTypeSystemMessage, msg, c.Messages)
		logutil.Debug(logSign, "orcollm: system message set")
		return nil
	}
	c.mu.Unlock()
	/* else {
		if c.Messages[0].GetRole() == "system" {
			// replace message
			c.Messages[0].(*SystemMessage).Content = content
		} else {
			// prepend message
			newMessages := make(MessageHistory, 0)
			newMessages = append(newMessages, NewSystemMessage(content))
			newMessages = append(newMessages, c.Messages...)
			c.Messages = newMessages

		}
	}*/
	err := fmt.Errorf("cannot set system message: it must be the first message")
	logutil.Error(logSign, "orcollm: %v", err)
	return err
}

// SendUserMessage sends a user message with text content and returns the assistant's response.
// If callback is nil, the response is non-streaming and returned directly.
// If callback is provided, the response is streamed, the callback is called for each chunk,
// and the accumulated response is also returned.
// Both the user message and assistant response are automatically added to history.
// Registered workflows are checked & executed before and after the LLM call.
// A context can optionally be provided. Cancellation, Deadline or Timout of the context will
// interrupt any child operation, i.e. actions with multiple iterations or tool calls.
// Each child operation (llm calls, tool calls, workflows) will also have own intenrnal timeout as spcified
// in the conversation options
func (c *Conversation) SendUserMessage(content string, callback StreamCallback, ctx context.Context) (*Response, error) {
	if ctx == nil {
		ctx = context.Background()
	}

	// Add user message to history (hold write lock briefly)
	userMsg := NewUserMessage(NewTextContent(content))
	c.mu.Lock()
	c.Messages = append(c.Messages, userMsg)
	c.mu.Unlock()

	logutil.Info(logSign, "orcollm: SendUserMessage (streaming: %v, history: %d messages)", callback != nil, len(c.Messages))
	c.Logger.fireMessageEvent(EventTypeUserMessage, userMsg, c.Messages)

	// Run pre-LLM workflows
	if errs := c.RunWorkflows(callback, ctx, c); len(errs) > 0 {
		logutil.Warn(logSign, "orcollm: pre-LLM workflow errors: %v", errs)
	}

	return c.sendResponse(callback, ctx)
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
func (c *Conversation) SendMultiUserMessage(callback StreamCallback, ctx context.Context, items ...ContentItem) (*Response, error) {
	if ctx == nil {
		ctx = context.Background()
	}

	// Add user message to history (hold write lock briefly)
	userMsg := NewUserMessage(items...)
	c.mu.Lock()
	c.Messages = append(c.Messages, userMsg)
	c.mu.Unlock()

	logutil.Info(logSign, "orcollm: SendMultiUserMessage (streaming: %v, history: %d messages, items: %d)", callback != nil, len(c.Messages), len(items))
	c.Logger.fireMessageEvent(EventTypeUserMessage, userMsg, c.Messages)

	// Run pre-LLM workflows
	if errs := c.RunWorkflows(callback, ctx, c); len(errs) > 0 {
		logutil.Warn(logSign, "orcollm: pre-LLM workflow errors: %v", errs)
	}

	return c.sendResponse(callback, ctx)
}

// SendToolMessage sends tool results and returns the assistant's response.
// If callback is nil, the response is non-streaming and returned directly.
// If callback is provided, the response is streamed, the callback is called for each chunk,
// and the accumulated response is also returned.
// Both the tool result and assistant response are automatically added to history.
// Registered workflows are checked & executed before and after the LLM call.
// A context can optionally be provided. Cancellation, Deadline or Timout of the context will
// interrupt any child operation, i.e. actions with multiple iterations or tool calls.
// Each child operation (llm calls, tool calls, workflows) will also have own intenrnal timeout as spcified
// in the conversation options
func (c *Conversation) SendToolMessage(toolresults []ToolExecutionResult, callback StreamCallback, ctx context.Context) (*Response, error) {
	logutil.Info(logSign, "orcollm: SendToolMessage (results: %d, streaming: %v)", len(toolresults), callback != nil)

	if ctx == nil {
		ctx = context.Background()
	}

	// Add tool results to history (hold write lock briefly per message)
	for _, toolresult := range toolresults {
		msg := NewToolMessage(toolresult.ID, toolresult.Result)
		c.mu.Lock()
		c.Messages = append(c.Messages, msg)
		c.mu.Unlock()
		c.Logger.fireMessageEvent(EventTypeToolMessage, msg, c.Messages)
	}

	// Run pre-LLM workflows at every new message appended to history
	if errs := c.RunWorkflows(callback, ctx, c); len(errs) > 0 {
		logutil.Warn(logSign, "orcollm: pre-LLM workflow errors: %v", errs)
	}

	return c.sendResponse(callback, ctx)
}

// =======================================================
// =============== internal send logics ==================
// =======================================================

// SetEnableReasoning sets the EnableReasoning flag. When true, thinking is enabled;
// when false, thinking is disabled. In both cases, reasoning_control is set to true
// and chat_template_kwargs.enable_thinking is set to the enabled value.
func (c *Conversation) SetEnableReasoning(enabled bool) {
	c.EnableReasoning = &enabled
}

// SetPreserveThinking sets the PreserveThinking flag. When true, historical reasoning
// traces are preserved in the conversation context (chat_template_kwargs.preserve_thinking).
func (c *Conversation) SetPreserveThinking(preserve bool) {
	c.PreserveThinking = &preserve
}

// buildReasoningFields constructs the top-level reasoning fields for Qwen-style
// thinking control. It merges its output into the provided base map (or creates a
// new one if base is nil), making it safe to chain with future builder methods
// without overwriting previously set fields. Returns (ReasoningControl, ChatTemplateKwargs)
// for SendRequest. These fields are serialized as top-level JSON keys.
// standard pattern to alter chat_template_kwargs
func (c *Conversation) buildReasoningFields(base map[string]any) map[string]any {
	if c.EnableReasoning == nil && c.PreserveThinking == nil {
		return base
	}

	// Use provided base map, or create a new one
	if base == nil {
		base = make(map[string]any)
	}

	if c.EnableReasoning != nil {
		// reasoning_control is always true when the field is set,
		// telling the server we are controlling reasoning behavior.
		base["enable_thinking"] = *c.EnableReasoning
	}

	if c.PreserveThinking != nil {
		base["preserve_thinking"] = *c.PreserveThinking
	}

	return base
}

// sendResponse handles the actual sending of the request and processing of the response.
func (c *Conversation) sendResponse(callback StreamCallback, ctx context.Context) (*Response, error) {

	// apply request timeout to llm operation
	respCtx := ctx
	if c.RequestTimeout > 0 {
		var cancel context.CancelFunc
		respCtx, cancel = context.WithTimeoutCause(ctx, c.RequestTimeout, fmt.Errorf("llm request timeout expired"))
		defer cancel()
	}

	// If callback is nil, use non-streaming
	if callback == nil {
		resp, err := c.sendWithContext(respCtx)
		if err != nil {
			logutil.Error(logSign, "orcollm: non-streaming send failed: %v", err)
			return nil, err
		}

		if resp.Timings != nil {
			c.Timings = resp.Timings
			c.Logger.fireTimingsEvent(resp.Timings, nil)
		}

		if resp.Usage != nil {
			c.promptTokens = resp.Usage.PromptTokens
			c.completionTokens = resp.Usage.CompletionTokens
			c.TotalTokens = resp.Usage.TotalTokens
		}

		if len(resp.Choices) > 0 {
			c.mu.Lock()
			c.Messages = append(c.Messages, resp.Choices[0].Message)
			c.mu.Unlock()
			c.Logger.fireMessageEvent(EventTypeAssistantMessage, resp.Choices[0].Message, c.Messages)
		}

		// Run post-LLM workflows
		if errs := c.RunWorkflows(callback, ctx, c); len(errs) > 0 {
			logutil.Warn(logSign, "orcollm: post-LLM workflow errors: %v", errs)
		}

		return resp, nil
	}

	// Streaming mode
	resp, err := c.sendStreamWithContext(respCtx, callback)
	if err != nil {
		logutil.Error(logSign, "orcollm: streaming send failed: %v", err)
		return nil, err
	}

	if resp.Timings != nil {
		c.Timings = resp.Timings
		c.Logger.fireTimingsEvent(resp.Timings, nil)
	}

	if resp.Usage != nil {
		c.promptTokens = resp.Usage.PromptTokens
		c.completionTokens = resp.Usage.CompletionTokens
		c.TotalTokens = resp.Usage.TotalTokens
	}

	if len(resp.Choices) > 0 {
		c.mu.Lock()
		c.Messages = append(c.Messages, resp.Choices[0].Message)
		c.mu.Unlock()
		c.Logger.fireMessageEvent(EventTypeAssistantMessage, resp.Choices[0].Message, c.Messages)
	}

	// Run post-LLM workflows
	if errs := c.RunWorkflows(callback, ctx, c); len(errs) > 0 {
		logutil.Warn(logSign, "orcollm: post-LLM workflow errors: %v", errs)
	}

	logutil.Info(logSign, "orcollm: sendResponse completed (total tokens: %d)", c.TotalTokens)
	return resp, nil
}

// sendWithContext sends the current conversation to the LLM with context
func (c *Conversation) sendWithContext(ctx context.Context) (*Response, error) {
	// Snapshot Messages under read lock so Clone can safely read at the same time
	c.mu.RLock()
	messagesCopy := make(MessageHistory, len(c.Messages))
	copy(messagesCopy, c.Messages)
	c.mu.RUnlock()

	request := SendRequest{
		Model:             c.Model,
		Messages:          messagesCopy,
		Temperature:       c.Temperature,
		TopP:              c.TopP,
		TopK:              c.TopK,
		MinP:              c.MinP,
		MaxTokens:         c.MaxTokens,
		PresencePenalty:   c.PresencePenalty,
		FrequencyPenalty:  c.FrequencyPenalty,
		RepetitionPenalty: c.RepetitionPenalty,
		Stop:              c.Stop,
		Seed:              c.Seed,
		Tools:             c.GetTools(),
		ToolChoice:        c.ToolChoice,
		// Additional llama.cpp parameters
		TopNSigma:       c.TopNSigma,
		TypicalP:        c.TypicalP,
		RepeatLastN:     c.RepeatLastN,
		IgnoreEOS:       c.IgnoreEOS,
		NKeep:           c.NKeep,
		NDiscard:        c.NDiscard,
		Grammar:         c.Grammar,
		LogitBias:       c.LogitBias,
		Mirostat:        c.Mirostat,
		MirostatTau:     c.MirostatTau,
		MirostatEta:     c.MirostatEta,
		ReasoningEffort: c.ReasoningEffort,

		// llama.cpp WebUI parameters
		ReturnProgress:  c.ReturnProgress,
		TimingsPerToken: c.TimingsPerToken,
		ReasoningFormat: c.ReasoningFormat,
		BackendSampling: c.BackendSampling,
	}

	// Set Qwen reasoning fields from single multi-return call
	ct := c.buildReasoningFields(request.ChatTemplateKwargs)
	//request.ReasoningControl = rc
	request.ChatTemplateKwargs = ct

	logutil.Debug(logSign, "orcollm: sendWithContext (model: %s, messages: %d, retries: %d)", request.Model, len(request.Messages), c.RequestRetries)

	var lastErr error
	for attempt := 0; attempt <= c.RequestRetries; attempt++ {
		if ctx.Err() != nil {
			lastErr = ctx.Err()
			break
		}
		if attempt > 0 {
			logutil.Debug(logSign, "orcollm: retry %d/%d (exponential backoff)", attempt, c.RequestRetries)
			// Exponential backoff: 100ms, 200ms, 400ms, 800ms, ... capped at 5s
			backoff := min(time.Duration(float64(100*time.Millisecond)*math.Pow(2, float64(attempt-1))), 5*time.Second)
			time.Sleep(backoff)
		}

		resp, err := c.client.Send(ctx, request)

		if len(resp.Choices) > 0 { // always signal AssistantMessage is complete
			if resp.Choices[0].Message != nil {
				close(resp.Choices[0].Message.StreamComplete)
			}
		}

		if err == nil {
			return resp, nil
		}
		lastErr = err
	}

	logutil.Error(logSign, "orcollm: sendWithContext failed after %d retries: %v", c.RequestRetries, lastErr)
	return nil, fmt.Errorf("failed after %d retries: %w", c.RequestRetries, lastErr)
}

// sendStreamWithContext sends a message with streaming and context, returning the accumulated response.
func (c *Conversation) sendStreamWithContext(ctx context.Context, callback StreamCallback) (*Response, error) {
	// Snapshot Messages under read lock so Clone can safely read at the same time
	c.mu.RLock()
	messagesCopy := make(MessageHistory, len(c.Messages))
	copy(messagesCopy, c.Messages)
	c.mu.RUnlock()

	request := SendRequest{
		Model:             c.Model,
		Messages:          messagesCopy,
		Temperature:       c.Temperature,
		TopP:              c.TopP,
		TopK:              c.TopK,
		MinP:              c.MinP,
		MaxTokens:         c.MaxTokens,
		PresencePenalty:   c.PresencePenalty,
		FrequencyPenalty:  c.FrequencyPenalty,
		RepetitionPenalty: c.RepetitionPenalty,
		Stop:              c.Stop,
		Seed:              c.Seed,
		Tools:             c.GetTools(),
		ToolChoice:        c.ToolChoice,

		Stream:        true,
		StreamOptions: c.StreamOptions, // Include stream options (for usage)

		// Additional llama.cpp parameters
		TopNSigma:       c.TopNSigma,
		TypicalP:        c.TypicalP,
		RepeatLastN:     c.RepeatLastN,
		IgnoreEOS:       c.IgnoreEOS,
		NKeep:           c.NKeep,
		NDiscard:        c.NDiscard,
		Grammar:         c.Grammar,
		LogitBias:       c.LogitBias,
		Mirostat:        c.Mirostat,
		MirostatTau:     c.MirostatTau,
		MirostatEta:     c.MirostatEta,
		ReasoningEffort: c.ReasoningEffort,

		// llama.cpp WebUI parameters
		ReturnProgress:  c.ReturnProgress,
		TimingsPerToken: c.TimingsPerToken,
		ReasoningFormat: c.ReasoningFormat,
		BackendSampling: c.BackendSampling,
	}

	// Set Qwen reasoning fields from single multi-return call
	ct := c.buildReasoningFields(request.ChatTemplateKwargs)
	request.ChatTemplateKwargs = ct

	// storage for streamed usage (survives retries)
	var tempID string
	var lastTimings *Timings

	var lastErr error

	attempt := 0
	for attempt = 0; attempt <= c.RequestRetries; attempt++ {
		if ctx.Err() != nil {
			lastErr = ctx.Err()
			break
		}
		if attempt > 0 {
			logutil.Debug(logSign, "orcollm: stream retry %d/%d (exponential backoff)", attempt, c.RequestRetries)
			// Exponential backoff: 100ms, 200ms, 400ms, 800ms, ... capped at 5s
			backoff := min(time.Duration(float64(100*time.Millisecond)*math.Pow(2, float64(attempt-1))), 5*time.Second)
			time.Sleep(backoff)
		}

		// Reset accumulators for each retry attempt to avoid state corruption
		accumulated := NewAssistantMessage()
		var accumulatedUsage *Usage

		// Wrap callback to accumulate chunks using AssistantMessage.streamBuilder
		wrappedCallback := func(chunk *StreamChunk, err error) {
			tempID = chunk.ID

			// Use streamBuilder for resilient delta accumulation
			accumulated.StreamBuilder(chunk, err)

			if err != nil {
				callback(chunk, accumulated, err)
				return
			}

			if chunk.Timings != nil {
				lastTimings = chunk.Timings
				accumulated.Timings = chunk.Timings
				c.Logger.fireTimingsEvent(chunk.Timings, nil)
			}

			if chunk.Usage != nil {
				accumulatedUsage = &Usage{
					PromptTokens:     chunk.Usage.PromptTokens,
					CompletionTokens: chunk.Usage.CompletionTokens,
					TotalTokens:      chunk.Usage.TotalTokens,
				}
			}
			callback(chunk, accumulated, nil)
		}

		// SendStream now returns the accumulated Response with Usage
		err := c.client.sendStream(ctx, request, wrappedCallback)
		accumulated.CloseBuilder()
		if err == nil {
			// Build Response from accumulated message (streamBuilder already sets role via NewAssistantMessage)
			accumulated.Role = "assistant"
			return &Response{
				ID:    tempID,
				Model: c.Model,
				Choices: []Choice{{
					Index:   0,
					Message: accumulated,
				}},
				Usage:   accumulatedUsage,
				Timings: lastTimings,
			}, nil
		}
		lastErr = err

		if ctx.Err() != nil {
			lastErr = ctx.Err()
			break
		}
	}

	logutil.Error(logSign, "orcollm: stream failed after %d retries: %v", attempt, lastErr)
	return nil, fmt.Errorf("stream failed after %d retries: %w", attempt, lastErr)
}

// =======================================================
// ====================== helpers ========================
// =======================================================

// GetMessages returns a copy of all messages in the conversation (thread-safe).
func (c *Conversation) GetMessages() MessageHistory {
	c.mu.RLock()
	defer c.mu.RUnlock()
	msgs := make(MessageHistory, len(c.Messages))
	copy(msgs, c.Messages)
	return msgs
}

// SetMessages replaces the entire conversation history with the provided messages.
// This is useful for injecting context (e.g., workbook maps, summaries) into the conversation.
func (c *Conversation) SetMessages(messages MessageHistory) {
	c.mu.Lock()
	c.Messages = messages
	c.mu.Unlock()
}

// AppendToSystemMessage appends text to the system message.
// Returns true if an existing message was modified, false if a new one was created.
func (c *Conversation) AppendToSystemMessage(suffix string) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	if len(c.Messages) > 0 {
		if sm, ok := c.Messages[0].(*SystemMessage); ok {
			sm.Content += suffix
			return true
		}
	}
	// No system message - prepend one
	newMessages := make([]MessageI, 0, len(c.Messages)+1)
	newMessages = append(newMessages, NewSystemMessage(suffix))
	newMessages = append(newMessages, c.Messages...)
	c.Messages = newMessages
	return false
}

// Clone creates a deep copy of the conversation with all tuning parameters.
// The cloned conversation starts with an empty message history and zeroed token counters.
// Tools are cloned only if keepTools is true.
func (c *Conversation) Clone(keepHistory, keepTools bool) *Conversation {
	retC := NewConversation(c.Model, c.client)

	retC.Name = c.Name

	// Clone stop sequences
	stop := make([]string, len(c.Stop))
	copy(stop, c.Stop)

	// Clone logit bias entries
	logitBias := make([]LogitBiasEntry, len(c.LogitBias))
	copy(logitBias, c.LogitBias)

	if keepHistory {
		c.mu.RLock()
		msgs, e := c.Messages.DeepCopy()
		c.mu.RUnlock()
		if e != nil {
			panic(e)
		}
		retC.Messages = msgs
	} else {
		retC.Messages = []MessageI{}
	}

	if c.Temperature != nil {
		retC.SetTemperature(*c.Temperature)
	}
	if c.TopP != nil {
		retC.SetTopP(*c.TopP)
	}
	if c.TopK != nil {
		retC.SetTopK(*c.TopK)
	}
	if c.MinP != nil {
		retC.SetMinP(*c.MinP)
	}
	if c.MaxTokens != nil {
		retC.SetMaxTokens(*c.MaxTokens)
	}
	if c.PresencePenalty != nil {
		retC.SetPresencePenalty(*c.PresencePenalty)
	}
	if c.FrequencyPenalty != nil {
		retC.SetFrequencyPenalty(*c.FrequencyPenalty)
	}
	if c.RepetitionPenalty != nil {
		retC.SetRepetitionPenalty(*c.RepetitionPenalty)
	}
	if c.Stop != nil {
		retC.SetStop(stop...)
	}
	if c.Seed != nil {
		retC.SetSeed(*c.Seed)
	}

	retC.RequestTimeout = c.RequestTimeout
	retC.RequestRetries = c.RequestRetries
	retC.StreamOptions = c.StreamOptions
	retC.ContextWindow = c.ContextWindow

	// Additional llama.cpp parameters)
	if c.TopNSigma != nil {
		retC.SetTopNSigma(*c.TopNSigma)
	}
	if c.TypicalP != nil {
		retC.SetTypicalP(*c.TypicalP)
	}
	if c.RepeatLastN != nil {
		retC.SetRepeatLastN(*c.RepeatLastN)
	}
	if c.IgnoreEOS != nil {
		retC.SetIgnoreEOS(*c.IgnoreEOS)
	}
	if c.NKeep != nil {
		retC.SetNKeep(*c.NKeep)
	}
	if c.NDiscard != nil {
		retC.SetNDiscard(*c.NDiscard)
	}
	if c.Grammar != nil {
		retC.SetGrammar(*c.Grammar)
	}
	if c.LogitBias != nil {
		retC.LogitBias = logitBias
	}
	if c.Mirostat != nil && c.MirostatTau != nil && c.MirostatEta != nil {
		retC.SetMirostat(*c.Mirostat, *c.MirostatTau, *c.MirostatEta)
	}
	if c.ReasoningEffort != nil {
		retC.SetReasoningEffort(*c.ReasoningEffort)
	}
	if c.EnableReasoning != nil {
		retC.SetEnableReasoning(*c.EnableReasoning)
	}
	if c.PreserveThinking != nil {
		retC.SetPreserveThinking(*c.PreserveThinking)
	}

	// llama.cpp WebUI parameters
	if c.ReturnProgress != nil {
		retC.SetReturnProgress(*c.ReturnProgress)
	}
	if c.TimingsPerToken != nil {
		retC.SetTimingsPerToken(*c.TimingsPerToken)
	}
	if c.ReasoningFormat != "" {
		retC.SetReasoningFormat(c.ReasoningFormat)
	} else {
		retC.SetReasoningFormat("auto")
	}
	if c.BackendSampling != nil {
		retC.SetBackendSampling(*c.BackendSampling)
	}

	if keepTools {
		retC.ToolRegistry = c.ToolRegistry
		retC.ToolChoice = c.ToolChoice
		// Deep-copy the enabled state so each session has independent tool toggles
		retC.ToolRegistry.enabled = c.ToolRegistry.CloneEnabled()
	}

	retC.Logger.OnEvent = func(ctx EventContext, data interface{}, history MessageHistory) {
		ctx.IsWorkflowContext = true
		c.Logger.fireEvent(ctx, data, history)
	}

	return retC
}

// DeleteReasoning removes reasoning content from the last assistant message.
// This is useful to save tokens while keeping the final response.
func (c *Conversation) DeleteReasoning() {
	c.mu.Lock()
	if len(c.Messages) == 0 {
		c.mu.Unlock()
		return
	}
	lastMsg := c.Messages[len(c.Messages)-1]
	c.mu.Unlock()
	if am, ok := lastMsg.(*AssistantMessage); ok {
		am.Reasoning = ""
	}
}

// DeleteLastMessage removes the last message from the conversation.
func (c *Conversation) DeleteLastMessage() {
	c.mu.Lock()
	if len(c.Messages) > 0 {
		c.Messages = c.Messages[:len(c.Messages)-1]
	}
	c.mu.Unlock()
}

// GetLastMessage returns the last message in the conversation.
func (c *Conversation) GetLastMessage() MessageI {
	c.mu.RLock()
	defer c.mu.RUnlock()
	if len(c.Messages) > 0 {
		return c.Messages[len(c.Messages)-1]
	}
	return nil
}

// LogAllMessages logs all messages in the conversation.
// Passes raw slices to fireEvent which handles DeepCopy internally.
func (c *Conversation) LogAllMessages() {
	c.mu.RLock()
	msgsLen := len(c.Messages)
	msgsCopy := make([]MessageI, msgsLen)
	copy(msgsCopy, c.Messages)
	c.mu.RUnlock()

	for i, m := range msgsCopy {
		switch m.GetRole() {
		case "user":
			c.Logger.fireMessageEvent(EventTypeUserMessage, m, msgsCopy[:i])
		case "assistant":
			c.Logger.fireMessageEvent(EventTypeAssistantMessage, m, msgsCopy[:i])
		case "tool":
			c.Logger.fireMessageEvent(EventTypeToolMessage, m, msgsCopy[:i])
		case "system":
			c.Logger.fireMessageEvent(EventTypeSystemMessage, m, msgsCopy[:i])
		}
	}
}

// RestoreFromBackup replaces the conversation's message history with the
// provided backup slice, resets token counters, logs the restored messages,
// and then decides what to do based on the last message role.
func (c *Conversation) RestoreFromBackup(backup MessageHistory, callback StreamCallback, ctx context.Context) (*Response, error) {
	// Deep copy the backup to avoid sharing pointers with the original slice
	msgs, err := backup.DeepCopy()
	if err != nil {
		return nil, fmt.Errorf("failed to deep copy backup messages: %w", err)
	}
	c.mu.Lock()
	c.Messages = msgs
	c.TotalTokens = 0
	c.promptTokens = 0
	c.completionTokens = 0
	c.mu.Unlock()

	// Log restored messages
	go c.LogAllMessages()

	if len(msgs) == 0 {
		return nil, nil
	}

	lastMsg := msgs[len(msgs)-1]
	switch lastMsg.GetRole() {
	case "user":
		// User message needs a response from the LLM
		if callback == nil {
			return c.sendWithContext(ctx)
		} else {
			return c.sendStreamWithContext(ctx, callback)
		}
	case "tool":
		// Tool result needs a response from the LLM
		if callback == nil {
			return c.sendWithContext(ctx)
		} else {
			return c.sendStreamWithContext(ctx, callback)
		}
	case "assistant":
		// Plain assistant message — nothing to do
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		return nil, nil
	case "system":
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		return nil, nil
	default:
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		return nil, nil
	}
}
