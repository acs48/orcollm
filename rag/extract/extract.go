// orcollm - Go LLM orchestration library for OpenAI-compatible APIs.
// Copyright (c) 2026 Carlo Seghi (https://github.com/acs48)
// SPDX-License-Identifier: MIT
// Project: https://github.com/acs48/orcollm
// Licensed under the MIT License; see the LICENSE file for details.

package extract

// ExtractDocx extracts text from a DOCX file
// Note: This requires a Python helper or external library
// For now, returns an error indicating external tool needed
func ExtractDocx(content []byte) string {
	// Placeholder - in production, use a Python bridge or external tool
	// For pure Go, you could use github.com/tealeg/xlsx for XLSX
	// or implement DOCX parsing (it's zipped XML)
	return "[DOCX extraction not implemented]"
}

// ExtractPDF extracts text from a PDF file
// Note: This requires a Python helper or external library
func ExtractPDF(content []byte) string {
	// Placeholder - in production, use pdfplumber via Python bridge
	// or a Go library like github.com/pdfcpu/pdfcpu
	return "[PDF extraction not implemented]"
}
