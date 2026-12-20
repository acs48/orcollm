// orcollm - Go LLM orchestration library for OpenAI-compatible APIs.
// Copyright (c) 2026 Carlo Seghi (https://github.com/acs48)
// SPDX-License-Identifier: MIT
// Project: https://github.com/acs48/orcollm
// Licensed under the MIT License; see the LICENSE file for details.

package orcollm

import (
	"context"
	"fmt"
	"sync"
)

// ConversationSnapshot manages a circular buffer of conversation snapshots
// allowing reverting to previous conversation states.
//
// Every trigger performs a blind copy of the current Messages slice into the
// next buffer slot, regardless of message roles or round completeness.
//
// Usage:
//
//	snapshot := llm.NewConversationSnapshot(conversation, 10) // Keep last 10 snapshots
//	conversation.AddWorkflow(snapshot)
type ConversationSnapshot struct {
	parent    *Conversation
	MaxSlots  int          // Maximum snapshots to keep (e.g., 10)
	buffer    [][]MessageI // Circular buffer of message slices
	head      int          // Next write position
	count     int          // Current number of snapshots in buffer
	currentID int64        // Auto-incrementing snapshot ID
	mu        sync.RWMutex // Thread-safety
}

// NewConversationSnapshot creates a new snapshot manager for a conversation.
// maxSlots specifies how many full message-slice snapshots to keep in the buffer.
// The snapshot workflow must be added to the conversation using AddWorkflow().
func NewConversationSnapshot(parent *Conversation, maxSlots int) *ConversationSnapshot {
	return &ConversationSnapshot{
		parent:   parent,
		MaxSlots: maxSlots,
		buffer:   make([][]MessageI, maxSlots),
	}
}

// CheckTrigger implements Workflowable interface.
// Always returns true whenever there is at least one message to snapshot,
// except for tool calls which must be bundled with the tool reply (conversation is not agent)
func (cs *ConversationSnapshot) CheckTrigger() bool {
	if len(cs.parent.Messages) == 0 {
		return false
	}

	if cs.parent.GetLastMessage().GetRole() == "assistant" {
		if len(cs.parent.GetLastMessage().GetToolCalls()) > 0 {
			return false
		}
	}

	return true
}

// Workflow implements Workflowable interface.
// Performs a blind deep-copy of the current Messages slice into the next
// circular-buffer slot. No round detection or duplicate checking.
func (cs *ConversationSnapshot) Workflow(callback StreamCallback, ctx context.Context) error {
	cs.mu.Lock()
	defer cs.mu.Unlock()

	msgs := cs.parent.Messages
	if len(msgs) == 0 {
		return nil
	}

	snap, e := cs.parent.Messages.DeepCopy()
	if e != nil {
		return e
	}

	// Write into circular buffer
	cs.buffer[cs.head] = snap
	cs.head = (cs.head + 1) % cs.MaxSlots
	if cs.count < cs.MaxSlots {
		cs.count++
	}

	cs.currentID++
	return nil
}

func (cs *ConversationSnapshot) String() string {
	return fmt.Sprintf("ConversationSnapshot (%d/%d slots)", cs.count, cs.MaxSlots)
}

// snapshotAt returns a copy of the snapshot at the given (0-based) position.
// Position 0 is the oldest snapshot, count-1 is the newest.
func (cs *ConversationSnapshot) snapshotAt(pos int) []MessageI {
	if pos < 0 || pos >= cs.count {
		return nil
	}
	realIdx := (cs.head - cs.count + pos + cs.MaxSlots) % cs.MaxSlots
	snap := cs.buffer[realIdx]
	if snap == nil {
		return nil
	}
	ret := make([]MessageI, len(snap))
	copy(ret, snap)
	return ret
}

// GetSnapshots returns all available snapshots oldest-first.
func (cs *ConversationSnapshot) GetSnapshots() [][]MessageI {
	cs.mu.RLock()
	defer cs.mu.RUnlock()

	result := make([][]MessageI, cs.count)
	for i := 0; i < cs.count; i++ {
		result[i] = cs.snapshotAt(i)
	}
	return result
}

// GetSnapshotCount returns the number of available snapshots.
func (cs *ConversationSnapshot) GetSnapshotCount() int {
	cs.mu.RLock()
	defer cs.mu.RUnlock()
	return cs.count
}

// GetLastSnapshot returns the most recent snapshot, or nil if none available.
func (cs *ConversationSnapshot) GetLastSnapshot() []MessageI {
	cs.mu.RLock()
	defer cs.mu.RUnlock()
	if cs.count == 0 {
		return nil
	}
	return cs.snapshotAt(cs.count - 1)
}

// GetSnapshot returns the snapshot at the given index (0 = oldest, count-1 = newest).
func (cs *ConversationSnapshot) GetSnapshot(index int) []MessageI {
	cs.mu.RLock()
	defer cs.mu.RUnlock()
	return cs.snapshotAt(index)
}

// RevertTo restores the conversation to the snapshot at the given index
// (0 = oldest, count-1 = newest). Returns the number of messages replaced.
//
// After restoring, it delegates to Conversation.restoreFromBackup which decides
// whether to send the restored messages to the LLM based on the last message role.
func (cs *ConversationSnapshot) RevertTo(index int, callback StreamCallback, ctx context.Context) (*Response, int, error) {
	cs.mu.Lock()
	snap := cs.snapshotAt(index)
	cs.mu.Unlock()

	if snap == nil {
		return nil, 0, fmt.Errorf("snapshot %d not found (count=%d)", index, cs.count)
	}

	oldLen := len(cs.parent.Messages)
	resp, err := cs.parent.RestoreFromBackup(snap, callback, ctx)
	removed := oldLen - len(cs.parent.Messages)
	if removed < 0 {
		removed = 0
	}
	return resp, removed, err
}

// RevertToLast restores to the most recent snapshot.
func (cs *ConversationSnapshot) RevertToLast(callback StreamCallback, ctx context.Context) (*Response, int, error) {
	cs.mu.RLock()
	count := cs.count
	cs.mu.RUnlock()

	if count == 0 {
		return nil, 0, fmt.Errorf("no snapshots available")
	}
	return cs.RevertTo(count-1, callback, ctx)
}

// Clear removes all snapshots and resets the ID counter.
func (cs *ConversationSnapshot) Clear() {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	for i := range cs.buffer {
		cs.buffer[i] = nil
	}
	cs.head = 0
	cs.count = 0
	cs.currentID = 0
}
