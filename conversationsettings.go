// orcollm - Go LLM orchestration library for OpenAI-compatible APIs.
// Copyright (c) 2026 Carlo Seghi (https://github.com/acs48)
// SPDX-License-Identifier: MIT
// Project: https://github.com/acs48/orcollm
// Licensed under the MIT License; see the LICENSE file for details.

package orcollm

import "time"

// SetTemperature sets the temperature for the conversation.
// Higher values (0.8-1.0) make output more random, lower (0.2-0.5) more deterministic.
// To unset (let server use default), use UnsetTemperature().
func (c *Conversation) SetTemperature(temp float64) {
	c.Temperature = &temp
}

// UnsetTemperature removes the temperature constraint, letting the server use its default.
func (c *Conversation) UnsetTemperature() {
	c.Temperature = nil
}

// SetTopP sets the top-p (nucleus sampling) parameter.
// Samples from the smallest set of tokens whose cumulative probability >= top_p.
// Typical range: 0.1-1.0, usually 0.9.
// To unset (let server use default), use UnsetTopP().
func (c *Conversation) SetTopP(topP float64) {
	c.TopP = &topP
}

// UnsetTopP removes the top-p constraint, letting the server use its default.
func (c *Conversation) UnsetTopP() {
	c.TopP = nil
}

// SetTopK sets the top-k sampling parameter.
// Limits sampling to the k most probable tokens.
// Typical range: 1-100, often 40.
// To unset (let server use default), use UnsetTopK().
func (c *Conversation) SetTopK(topK int) {
	c.TopK = &topK
}

// UnsetTopK removes the top-k constraint, letting the server use its default.
func (c *Conversation) UnsetTopK() {
	c.TopK = nil
}

// SetMinP sets the min-p sampling parameter.
// Only tokens with probability >= min_p * max_probability are considered.
// This removes low-probability noise from the candidate set.
// Typical range: 0.0-1.0, default 0.0 (disabled).
// Supported by llama.cpp and OpenAI-compatible servers.
// To unset (let server use default), use UnsetMinP().
func (c *Conversation) SetMinP(minP float64) {
	c.MinP = &minP
}

// UnsetMinP removes the min-p constraint, letting the server use its default.
func (c *Conversation) UnsetMinP() {
	c.MinP = nil
}

// SetMaxTokens sets the maximum number of tokens to generate.
// To unset (let server use default), use UnsetMaxTokens().
func (c *Conversation) SetMaxTokens(tokens int) {
	c.MaxTokens = &tokens
}

// UnsetMaxTokens removes the max tokens constraint, letting the server use its default.
func (c *Conversation) UnsetMaxTokens() {
	c.MaxTokens = nil
}

// SetPresencePenalty sets the presence penalty.
// Positive values penalize new tokens based on whether they appear in text so far.
// Typical range: -2.0 to 2.0, default 0.
// To unset (let server use default), use UnsetPresencePenalty().
func (c *Conversation) SetPresencePenalty(penalty float64) {
	c.PresencePenalty = &penalty
}

// UnsetPresencePenalty removes the presence penalty constraint, letting the server use its default.
func (c *Conversation) UnsetPresencePenalty() {
	c.PresencePenalty = nil
}

// SetFrequencyPenalty sets the frequency penalty.
// Positive values penalize new tokens based on their frequency in text so far.
// Typical range: -2.0 to 2.0, default 0.
// To unset (let server use default), use UnsetFrequencyPenalty().
func (c *Conversation) SetFrequencyPenalty(penalty float64) {
	c.FrequencyPenalty = &penalty
}

// UnsetFrequencyPenalty removes the frequency penalty constraint, letting the server use its default.
func (c *Conversation) UnsetFrequencyPenalty() {
	c.FrequencyPenalty = nil
}

// SetRepetitionPenalty sets the repetition penalty (llama.cpp specific).
// Controls how strongly the model penalizes repeated text sequences.
// Values > 1.0 discourage repetition, < 1.0 encourage it, 1.0 = no penalty.
// Typical range: 0.1 to 2.0. When unset, llama.cpp uses its default (typically 1.0).
// To unset (let server use default), use UnsetRepetitionPenalty().
func (c *Conversation) SetRepetitionPenalty(penalty float64) {
	c.RepetitionPenalty = &penalty
}

// UnsetRepetitionPenalty removes the repetition penalty constraint, letting the server use its default.
func (c *Conversation) UnsetRepetitionPenalty() {
	c.RepetitionPenalty = nil
}

// SetTopNSigma enables Top N Sigma sampling.
// Keeps tokens within N standard deviations of the mean probability.
// Set to -1.0 to disable (default).
//
// SUPPORT: llama.cpp specific (not in OpenAI API)
func (c *Conversation) SetTopNSigma(val float64) {
	c.TopNSigma = &val
}

// UnsetTopNSigma removes Top N Sigma sampling, letting the server use its default.
func (c *Conversation) UnsetTopNSigma() {
	c.TopNSigma = nil
}

// SetTypicalP enables locally typical sampling.
// Considers how typical a token is given its context. 1.0 = disabled.
// Typical range: 0.0-1.0.
//
// SUPPORT: llama.cpp specific (not in OpenAI API)
func (c *Conversation) SetTypicalP(val float64) {
	c.TypicalP = &val
}

// UnsetTypicalP removes locally typical sampling, letting the server use its default.
func (c *Conversation) UnsetTypicalP() {
	c.TypicalP = nil
}

// SetRepeatLastN sets the window size (in tokens) for repeat_penalty scanning.
// Larger values look back further for repetitions. Default: 64.
//
// SUPPORT: llama.cpp specific (not in OpenAI API)
func (c *Conversation) SetRepeatLastN(val int) {
	c.RepeatLastN = &val
}

// UnsetRepeatLastN removes the repeat_last_n setting, letting the server use its default.
func (c *Conversation) UnsetRepeatLastN() {
	c.RepeatLastN = nil
}

// SetIgnoreEOS controls whether the EOS (End-Of-Sequence) token is ignored.
// When true, the model can generate beyond its normal stopping point.
//
// SUPPORT: llama.cpp specific (not in OpenAI API)
func (c *Conversation) SetIgnoreEOS(val bool) {
	c.IgnoreEOS = &val
}

// UnsetIgnoreEOS removes the ignore_eos setting, letting the server use its default.
func (c *Conversation) UnsetIgnoreEOS() {
	c.IgnoreEOS = nil
}

// SetNKeep sets the number of tokens to keep from the prompt during context discard.
// Ensures system prompt is preserved when context window is full.
//
// SUPPORT: llama.cpp specific (not in OpenAI API)
func (c *Conversation) SetNKeep(val int) {
	c.NKeep = &val
}

// UnsetNKeep removes the n_keep setting, letting the server use its default.
func (c *Conversation) UnsetNKeep() {
	c.NKeep = nil
}

// SetNDiscard sets the number of tokens to discard on context window overflow.
//
// SUPPORT: llama.cpp specific (not in OpenAI API)
func (c *Conversation) SetNDiscard(val int) {
	c.NDiscard = &val
}

// UnsetNDiscard removes the n_discard setting, letting the server use its default.
func (c *Conversation) UnsetNDiscard() {
	c.NDiscard = nil
}

// SetGrammar sets a BNF grammar string to constrain generation to valid syntax.
// Useful for forcing JSON output, SQL queries, or any structured format.
// Pass nil or call UnsetGrammar() to disable.
//
// SUPPORT: llama.cpp specific (not in OpenAI API)
func (c *Conversation) SetGrammar(grammar string) {
	c.Grammar = &grammar
}

// UnsetGrammar removes grammar constraints, letting the model generate freely.
func (c *Conversation) UnsetGrammar() {
	c.Grammar = nil
}

// SetMirostat enables Mirostat sampling.
// mode: 0 = disabled, 1 = Mirostat, 2 = Mirostat V2.
// Maintains a target perplexity during generation.
//
// SUPPORT: llama.cpp specific (not in OpenAI API)
func (c *Conversation) SetMirostat(mode int, tau, eta float64) {
	c.Mirostat = &mode
	c.MirostatTau = &tau
	c.MirostatEta = &eta
}

// UnsetMirostat disables Mirostat sampling, letting the server use its default.
func (c *Conversation) UnsetMirostat() {
	c.Mirostat = nil
	c.MirostatTau = nil
	c.MirostatEta = nil
}

// SetReasoningEffort controls the reasoning effort for reasoning models (OpenAI o1, o3, etc.).
// Valid values: "low", "medium", "high". Set to "low" to minimize reasoning tokens,
// "high" for maximum reasoning depth. When unset, the server uses its default behavior.
//
// SUPPORT: OpenAI official API (not in llama.cpp)
func (c *Conversation) SetReasoningEffort(effort string) {
	c.ReasoningEffort = &effort
}

// UnsetReasoningEffort removes the reasoning effort constraint, letting the server use its default.
func (c *Conversation) UnsetReasoningEffort() {
	c.ReasoningEffort = nil
}

// SetReturnProgress enables progress information in the response.
// Returns timing and progress data during generation.
//
// SUPPORT: llama.cpp WebUI specific (not in OpenAI API)
func (c *Conversation) SetReturnProgress(enable bool) {
	c.ReturnProgress = &enable
}

// UnsetReturnProgress removes the return_progress setting, letting the server use its default.
func (c *Conversation) UnsetReturnProgress() {
	c.ReturnProgress = nil
}

// SetTimingsPerToken enables per-token timing information in the streamed response.
// Returns detailed timing data for each generated token.
//
// SUPPORT: llama.cpp WebUI specific (not in OpenAI API)
func (c *Conversation) SetTimingsPerToken(enable bool) {
	c.TimingsPerToken = &enable
}

// UnsetTimingsPerToken removes the timings_per_token setting, letting the server use its default.
func (c *Conversation) UnsetTimingsPerToken() {
	c.TimingsPerToken = nil
}

// SetReasoningFormat controls how reasoning/thought content is formatted in the response.
// Valid values: "auto", "markdown", "plain", "hidden".
//
// SUPPORT: llama.cpp WebUI specific (not in OpenAI API)
func (c *Conversation) SetReasoningFormat(format string) {
	c.ReasoningFormat = format
}

// UnsetReasoningFormat removes the reasoning_format setting, letting the server use its default.
func (c *Conversation) UnsetReasoningFormat() {
	c.ReasoningFormat = "auto"
}

// SetBackendSampling controls whether the backend handles sampling.
// When false, disables backend-side sampling (client handles it).
//
// SUPPORT: llama.cpp WebUI specific (not in OpenAI API)
func (c *Conversation) SetBackendSampling(enable bool) {
	c.BackendSampling = &enable
}

// UnsetBackendSampling removes the backend_sampling setting, letting the server use its default.
func (c *Conversation) UnsetBackendSampling() {
	c.BackendSampling = nil
}

// SetStop sets stop sequences
func (c *Conversation) SetStop(sequences ...string) {
	c.Stop = sequences
}

// SetSeed sets the random seed for reproducible results.
// To unset (let server use default), use UnsetSeed().
func (c *Conversation) SetSeed(seed int64) {
	c.Seed = &seed
}

// UnsetSeed removes the seed constraint, letting the server use its default.
func (c *Conversation) UnsetSeed() {
	c.Seed = nil
}

// SetRequestTimeout sets the timeout for requests
func (c *Conversation) SetWorkflowTimeout(duration time.Duration) {
	c.WorkflowTimeout = duration
}

// SetRequestTimeout sets the timeout for requests
func (c *Conversation) SetToolsTimeout(duration time.Duration) {
	c.ToolsTimeout = duration
}

// SetRequestTimeout sets the timeout for requests
func (c *Conversation) SetRequestTimeout(duration time.Duration) {
	c.RequestTimeout = duration
}

// SetRequestRetries sets the number of retries for failed requests
func (c *Conversation) SetRequestRetries(count int) {
	c.RequestRetries = count
}

// SetToolChoice sets the tool choice behavior
// Can be: "auto" (default), "none", "required", or {"type": "function", "function": {"name": "tool_name"}}
func (c *Conversation) SetToolChoice(choice interface{}) {
	c.ToolChoice = choice
}

// SetContextWindow sets the model total context window
func (c *Conversation) SetContextWindow(count int) {
	c.ContextWindow = count
}

// EnableStreamUsage enables the usage field in streaming responses.
// This is enabled by default; this method is provided for API consistency.
// This sets stream_options: {include_usage: true} which some servers (including newer llama.cpp) support.
func (c *Conversation) EnableStreamUsage() {
	c.StreamOptions = StreamOptions{IncludeUsage: true}
}

// DisableStreamUsage disables the usage field in streaming responses.
// Use this only if your server doesn't support stream_options or you want to reduce response size.
func (c *Conversation) DisableStreamUsage() {
	c.StreamOptions = StreamOptions{IncludeUsage: false}
}

// RequireTool forces the LLM to call a specific tool
func (c *Conversation) RequireTool(toolName string) {
	c.ToolChoice = map[string]interface{}{
		"type": "function",
		"function": map[string]string{
			"name": toolName,
		},
	}
}
