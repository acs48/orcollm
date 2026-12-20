// orcollm - Go LLM orchestration library for OpenAI-compatible APIs.
// Copyright (c) 2026 Carlo Seghi (https://github.com/acs48)
// SPDX-License-Identifier: MIT
// Project: https://github.com/acs48/orcollm
// Licensed under the MIT License; see the LICENSE file for details.

package extract

import (
	"regexp"
	"strings"
)

// ExtractMarkdown extracts plain text from markdown content.
// Sections are split at heading boundaries (#, ##, etc.) and double newlines.
// Markdown syntax (bold, italic, links, code) is stripped while preserving structure.
// Returns text with "\n\n" between sections (ready for ChunkWithSections).
func ExtractMarkdown(content []byte) string {
	text := string(content)
	text = strings.TrimSpace(text)

	// Strip markdown syntax but preserve headings and structure
	text = stripMarkdownSyntax(text)

	var sections []string

	// Split by heading lines to create sections
	// Headings: # Title, ## Title, ### Title, etc.
	headingRe := regexp.MustCompile(`^#{1,6}\s+.+$`)

	// First, split the document into blocks by double newline
	rawBlocks := strings.Split(text, "\n\n")

	for _, block := range rawBlocks {
		block = strings.TrimSpace(block)
		if block == "" {
			continue
		}

		// Check if block starts with a heading
		lines := strings.SplitN(block, "\n", 2)
		if len(lines) > 0 && headingRe.MatchString(strings.TrimSpace(lines[0])) {
			// This block starts a new section - the heading is the first line
			sections = append(sections, block)
		} else if len(sections) > 0 {
			// Append to the previous section with "\n\n" separator
			sections[len(sections)-1] = sections[len(sections)-1] + "\n\n" + block
		} else {
			// First block without heading - start first section
			sections = append(sections, block)
		}
	}

	if len(sections) == 0 {
		// Fallback: entire text is one section
		return text
	}

	// Join sections with "\n\n"
	return strings.Join(sections, "\n\n")
}

// ExtractText returns plain text from a text file.
// The text should contain "\n\n" between sections for proper chunking.
func ExtractText(content []byte) string {
	text := strings.TrimSpace(string(content))
	if text == "" {
		return ""
	}

	// Split by double newline, trim each part, rejoin
	parts := strings.Split(text, "\n\n")
	var sections []string
	for _, part := range parts {
		trimmed := strings.TrimSpace(part)
		if trimmed != "" {
			sections = append(sections, trimmed)
		}
	}

	if len(sections) == 0 {
		return text
	}

	return strings.Join(sections, "\n\n")
}

// stripMarkdownSyntax removes common markdown formatting characters
// while preserving structure (headings, paragraphs, etc.).
// Links are converted to: text [link: url]
func stripMarkdownSyntax(text string) string {
	// Remove inline code backticks
	text = strings.ReplaceAll(text, "`", "")

	// Remove bold/italic markers
	text = strings.ReplaceAll(text, "**", "")
	text = strings.ReplaceAll(text, "__", "")
	text = strings.ReplaceAll(text, "*", "")
	text = strings.ReplaceAll(text, "_", "")

	// Remove images first: ![alt](url) -> (removed)
	// Must run BEFORE link extraction so ![alt](url) is not matched as a link
	imgRe := regexp.MustCompile(`!\[([^\]]*)\]\([^)]*\)`)
	text = imgRe.ReplaceAllString(text, "")

	// Now extract links: [text](url) -> text [link: url]
	linkRe := regexp.MustCompile(`\[([^\]]*)\]\(([^)]*)\)`)
	text = linkRe.ReplaceAllStringFunc(text, func(match string) string {
		submatches := linkRe.FindStringSubmatch(match)
		if len(submatches) >= 3 {
			linkText := strings.TrimSpace(submatches[1])
			linkURL := strings.TrimSpace(submatches[2])
			if linkURL != "" {
				return linkText + " [link: " + linkURL + "]"
			}
			return linkText
		}
		return match
	})

	// Remove blockquotes
	text = strings.ReplaceAll(text, "> ", "")

	return text
}
