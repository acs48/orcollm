// orcollm - Go LLM orchestration library for OpenAI-compatible APIs.
// Copyright (c) 2026 Carlo Seghi (https://github.com/acs48)
// SPDX-License-Identifier: MIT
// Project: https://github.com/acs48/orcollm
// Licensed under the MIT License; see the LICENSE file for details.

package extract

import (
	"bytes"
	"io"
	"net/http"
	"strings"

	"golang.org/x/net/html"
)

// ExtractHTML extracts plain text from HTML content
// It strips all HTML tags and preserves text content with section separation.
// Block-level elements are separated by "\n\n" to mark natural section boundaries.
func ExtractHTML(htmlContent []byte) string {
	doc, err := html.Parse(bytes.NewReader(htmlContent))
	if err != nil {
		// Fallback: return raw content if parsing fails
		return string(htmlContent)
	}

	var buf bytes.Buffer
	extractText(doc, &buf)

	return strings.TrimSpace(buf.String())
}

// extractText recursively extracts text from HTML nodes.
// Block-level elements are separated by "\n\n" to mark section boundaries.
// Anchor hrefs are appended as "link: <url>" after the link text.
func extractText(n *html.Node, buf *bytes.Buffer) {
	if n.Type == html.TextNode {
		text := strings.TrimSpace(n.Data)
		if text != "" {
			buf.WriteString(text)
			buf.WriteString(" ")
		}
		return
	}

	// Skip script and style tags
	if n.Type == html.ElementNode {
		if n.Data == "script" || n.Data == "style" || n.Data == "noscript" {
			return
		}

		// For block-level elements, add section separator
		// This creates natural boundaries for chunking
		if isBlockElement(n.Data) {
			// Add separator before processing children (if buffer has content)
			if buf.Len() > 0 {
				buf.WriteString("\n\n")
			}
		}

		// For anchor tags, append the href after processing children
		if n.Data == "a" {
			for _, attr := range n.Attr {
				if attr.Key == "href" {
					// Process children (link text) first
					for c := n.FirstChild; c != nil; c = c.NextSibling {
						extractText(c, buf)
					}
					// Append the link URL
					href := strings.TrimSpace(attr.Val)
					if href != "" {
						buf.WriteString("[link: ")
						buf.WriteString(href)
						buf.WriteString("] ")
					}
					return // Skip the generic children loop below
				}
			}
		}
	}

	for c := n.FirstChild; c != nil; c = c.NextSibling {
		extractText(c, buf)
	}
}

// isBlockElement returns true for HTML elements that define section boundaries.
// These elements will be separated by "\n\n" in the extracted text.
func isBlockElement(tag string) bool {
	blockElements := map[string]bool{
		// Headings - always sections
		"h1": true, "h2": true, "h3": true, "h4": true, "h5": true, "h6": true,
		// Paragraphs and divs
		"p": true, "div": true,
		// Lists
		"li": true, "ul": true, "ol": true,
		// Tables
		"table": true, "thead": true, "tbody": true, "tfoot": true, "tr": true, "th": true, "td": true,
		// Semantic sections
		"section": true, "article": true, "header": true, "footer": true,
		"nav": true, "aside": true, "main": true,
		// Other block elements
		"blockquote": true, "pre": true, "figure": true, "figcaption": true,
		"details": true, "summary": true, "hr": true,
	}
	return blockElements[tag]
}

// ExtractHTMLURL fetches a URL and extracts HTML content
func ExtractHTMLURL(url string) []byte {
	resp, err := http.Get(url)
	if err != nil {
		return []byte{}
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return []byte{}
	}

	return (body)
}
