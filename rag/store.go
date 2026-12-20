// orcollm - Go LLM orchestration library for OpenAI-compatible APIs.
// Copyright (c) 2026 Carlo Seghi (https://github.com/acs48)
// SPDX-License-Identifier: MIT
// Project: https://github.com/acs48/orcollm
// Licensed under the MIT License; see the LICENSE file for details.

package rag

import (
	"context"
	"database/sql"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"sort"
	"strings"
	"time"

	_ "github.com/mattn/go-sqlite3"
)

// Store handles SQLite database operations for RAG
type Store struct {
	DatabasePath string `formgen:"desc=[Database path];default=[store.db];tab=[Storage];isrequired"`
	db           *sql.DB
}

// NewStore creates a new SQLite store with optimized configuration for
// single-process, multi-goroutine usage.
//
// Configuration:
//   - WAL mode: allows concurrent reads and writes
//   - Busy timeout: waits up to 5 seconds for locks before failing
//   - Single connection: SQLite limitation for thread safety
func NewStore(dbPath string) (*Store, error) {

	store := &Store{DatabasePath: dbPath}
	if err := store.Init(); err != nil {
		return nil, err
	}

	return store, nil
}

func NewEmptyStore() *Store {
	return &Store{}
}

// Init creates the required tables if they don't exist
func (s *Store) Init() error {

	// Use URI with WAL mode enabled for better concurrent access
	uri := "file:" + s.DatabasePath + "?_busy_timeout=5000&_journal_mode=WAL&_synchronous=NORMAL"
	db, err := sql.Open("sqlite3", uri)
	if err != nil {
		return fmt.Errorf("failed to open database: %w", err)
	}

	// SQLite is thread-safe but each connection should be used serially
	// SetMaxOpenConns(1) ensures we use a single connection for this process
	db.SetMaxOpenConns(1)
	db.SetMaxIdleConns(1)
	db.SetConnMaxLifetime(time.Hour)
	s.db = db

	schema := `
	CREATE TABLE IF NOT EXISTS documents (
		id TEXT PRIMARY KEY,
		content TEXT NOT NULL,
		sections TEXT,
		metadata TEXT,
		source TEXT NOT NULL,
		created_at DATETIME DEFAULT CURRENT_TIMESTAMP
	);

	CREATE TABLE IF NOT EXISTS chunks (
		id TEXT PRIMARY KEY,
		doc_id TEXT NOT NULL,
		content TEXT NOT NULL,
		embedding BLOB NOT NULL,
		metadata TEXT,
		source TEXT NOT NULL,
		idx INTEGER NOT NULL,
		section_idx INTEGER NOT NULL,
		created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
		FOREIGN KEY (doc_id) REFERENCES documents(id)
	);

	CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);
	CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source);
	CREATE INDEX IF NOT EXISTS idx_chunks_section_idx ON chunks(section_idx);
	`

	_, err = s.db.Exec(schema)

	return err
}

// float32ToBytes converts a slice of float32 to bytes
func float32ToBytes(floats []float32) []byte {
	bytes := make([]byte, len(floats)*4)
	for i, f := range floats {
		binary.LittleEndian.PutUint32(bytes[i*4:], math.Float32bits(f))
	}
	return bytes
}

// bytesToFloat32 converts bytes to a slice of float32
func bytesToFloat32(bytes []byte) []float32 {
	floats := make([]float32, len(bytes)/4)
	for i := range floats {
		floats[i] = math.Float32frombits(binary.LittleEndian.Uint32(bytes[i*4:]))
	}
	return floats
}

// InsertDocumentAndChunks atomically inserts a document and all its chunks in a
// single database transaction. This ensures consistency: either both the
// document and its chunks are stored, or neither is (no orphaned rows).
func (s *Store) InsertDocumentAndChunks(ctx context.Context, doc *Document, chunks []*Chunk) error {
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return fmt.Errorf("failed to begin transaction: %w", err)
	}
	defer tx.Rollback()

	// Insert the document
	sectionsJSON, _ := json.Marshal(doc.Sections)
	if _, err := tx.ExecContext(
		ctx,
		"INSERT OR REPLACE INTO documents (id, content, sections, metadata, source) VALUES (?, ?, ?, ?, ?)",
		doc.ID, doc.Content, string(sectionsJSON), string(doc.Metadata.MarshalJSONBytes()), doc.Source,
	); err != nil {
		return fmt.Errorf("failed to insert document %s: %w", doc.ID, err)
	}

	// Insert all chunks
	stmt, err := tx.PrepareContext(
		ctx,
		`INSERT OR REPLACE INTO chunks (id, doc_id, content, embedding, metadata, source, idx, section_idx) 
		 VALUES (?, ?, ?, ?, ?, ?, ?, ?)`,
	)
	if err != nil {
		return fmt.Errorf("failed to prepare chunk statement: %w", err)
	}
	defer stmt.Close()

	for _, chunk := range chunks {
		if _, err := stmt.ExecContext(
			ctx,
			chunk.ID, chunk.DocID, chunk.Content, float32ToBytes(chunk.Embedding),
			string(chunk.Metadata.MarshalJSONBytes()), chunk.Source, chunk.Index, chunk.SectionIndex,
		); err != nil {
			return fmt.Errorf("failed to insert chunk %s: %w", chunk.ID, err)
		}
	}

	return tx.Commit()
}

// GetChunk retrieves a chunk by ID
func (s *Store) GetChunk(id string) (*Chunk, error) {
	var chunk Chunk
	var embeddingBytes []byte
	var metadataJSON string

	err := s.db.QueryRow(
		`SELECT id, doc_id, content, embedding, metadata, source, idx, section_idx 
		 FROM chunks WHERE id = ?`, id,
	).Scan(&chunk.ID, &chunk.DocID, &chunk.Content, &embeddingBytes, &metadataJSON, &chunk.Source, &chunk.Index, &chunk.SectionIndex)

	if err != nil {
		return nil, err
	}

	chunk.Embedding = bytesToFloat32(embeddingBytes)
	chunk.Metadata = UnmarshalMetadata([]byte(metadataJSON))

	return &chunk, nil
}

// GetChunks retrieves multiple chunks by IDs
func (s *Store) GetChunks(ids []string) ([]*Chunk, error) {
	if len(ids) == 0 {
		return []*Chunk{}, nil
	}

	placeholders := strings.Repeat("?, ", len(ids)-1) + "?"
	query := fmt.Sprintf(
		`SELECT id, doc_id, content, embedding, metadata, source,  idx, section_idx 
		 FROM chunks WHERE id IN (%s)`, placeholders,
	)

	args := make([]any, len(ids))
	for i, id := range ids {
		args[i] = id
	}

	rows, err := s.db.Query(query, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	chunks := make([]*Chunk, 0, len(ids))
	for rows.Next() {
		var chunk Chunk
		var embeddingBytes []byte
		var metadataJSON string

		if err := rows.Scan(&chunk.ID, &chunk.DocID, &chunk.Content, &embeddingBytes, &metadataJSON, &chunk.Source, &chunk.Index, &chunk.SectionIndex); err != nil {
			return nil, err
		}

		chunk.Embedding = bytesToFloat32(embeddingBytes)
		chunk.Metadata = UnmarshalMetadata([]byte(metadataJSON))
		chunks = append(chunks, &chunk)
	}
	if rows.Err() != nil {
		return nil, fmt.Errorf("error in getChunks: %v", rows.Err())
	}

	return chunks, nil
}

// Search performs cosine similarity search and returns top-k results.
// If tags is non-empty, only chunks whose metadata tags contain any of the provided tags are searched (OR logic).
func (s *Store) Search(ctx context.Context, queryEmbedding []float32, topK int, minP float32, tags []string) ([]*SearchResult, error) {

	// Build query with optional tag filter using SQLite JSON1
	var query string
	var args []any
	if len(tags) > 0 {
		// OR logic: chunk matches if its metadata contains any of the provided tags
		conditions := make([]string, len(tags))
		args = make([]any, len(tags))
		for i, tag := range tags {
			conditions[i] = `EXISTS (
				SELECT 1 FROM json_each(json_extract(metadata, '$.tags'))
				WHERE LOWER(json_each.value) = LOWER(?)
			)`
			args[i] = tag
		}
		whereClause := strings.Join(conditions, " OR ")
		query = fmt.Sprintf(`SELECT id, doc_id, content, embedding, metadata, source, idx, section_idx
			FROM chunks WHERE %s`, whereClause)
	} else {
		query = `SELECT id, doc_id, content, embedding, metadata, source, idx, section_idx FROM chunks`
	}

	rows, err := s.db.QueryContext(ctx, query, args...)
	if err != nil {
		return nil, fmt.Errorf("failed to query chunks: %w", err)
	}
	defer rows.Close()

	results := make([]*SearchResult, 0)
	for rows.Next() {
		var chunk Chunk
		var embeddingBytes []byte
		var metadataJSON string

		if err := rows.Scan(&chunk.ID, &chunk.DocID, &chunk.Content, &embeddingBytes, &metadataJSON, &chunk.Source, &chunk.Index, &chunk.SectionIndex); err != nil {
			continue
		}

		chunk.Embedding = bytesToFloat32(embeddingBytes)
		chunk.Metadata = UnmarshalMetadata([]byte(metadataJSON))

		similarity, err := cosineSimilarity(queryEmbedding, chunk.Embedding)
		if err != nil {
			return nil, err
		}

		results = append(results, &SearchResult{
			Chunk:      &chunk,
			Similarity: similarity,
		})
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("error scanning query results: %w", err)
	}

	// Sort by similarity (descending)
	sort.Slice(results, func(i, j int) bool {
		return results[i].Similarity > results[j].Similarity
	})

	// Assign ranks and truncate to top-k
	for i := 0; i < len(results) && i < topK; i++ {
		results[i].Rank = i + 1
	}
	results = results[:min(topK, len(results))]

	// Filter out results below minP threshold.
	// minP is the minimum cosine similarity score. Results with similarity < minP are discarded.
	// Results are sorted by similarity descending, so we truncate at the first result below minP.
	// If minP is 0, no filtering is applied (all top-k results are kept).
	// If all results are below minP, an empty slice is returned.
	if minP > 0 {
		for i, r := range results {
			if r.Similarity < minP {
				results = results[:i]
				break
			}
		}
	}

	return results, nil
}

// cosineSimilarity computes cosine similarity between two vectors
func cosineSimilarity(a, b []float32) (float32, error) {
	if len(a) != len(b) {
		return 0, fmt.Errorf("size of embedding vector mismatch; different embedder used for query and document embedding? try parse documents again")
	}

	var dot, normA, normB float32
	for i := range a {
		dot += a[i] * b[i]
		normA += a[i] * a[i]
		normB += b[i] * b[i]
	}

	if normA == 0 || normB == 0 {
		return 0., nil
	}

	return dot / (float32(math.Sqrt(float64(normA*normB))) + 1e-8), nil
}

// CountChunks returns the total number of chunks in the database
func (s *Store) CountChunks(ctx context.Context) (int, error) {
	var count int
	err := s.db.QueryRowContext(ctx, "SELECT COUNT(*) FROM chunks").Scan(&count)
	return count, err
}

// CountDocuments returns the total number of documents in the database
func (s *Store) CountDocuments(ctx context.Context) (int, error) {
	var count int
	err := s.db.QueryRowContext(ctx, "SELECT COUNT(*) FROM documents").Scan(&count)
	return count, err
}

// DeleteChunks deletes chunks by document ID
func (s *Store) DeleteChunksByDocID(docID string) error {
	_, err := s.db.Exec("DELETE FROM chunks WHERE doc_id = ?", docID)
	return err
}

// DeleteDocument atomically deletes a document and all its associated chunks
// in a single transaction. This ensures consistency: either both deletions
// succeed or neither happens.
func (s *Store) DeleteDocument(ctx context.Context, docID string) error {
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return fmt.Errorf("failed to begin transaction: %w", err)
	}
	defer tx.Rollback()

	// Delete chunks first (foreign key dependency)
	if _, err := tx.ExecContext(
		ctx,
		"DELETE FROM chunks WHERE doc_id = ?", docID,
	); err != nil {
		return fmt.Errorf("failed to delete chunks for document %s: %w", docID, err)
	}

	// Delete the document itself
	if _, err := tx.ExecContext(
		ctx,
		"DELETE FROM documents WHERE id = ?", docID,
	); err != nil {
		return fmt.Errorf("failed to delete document %s: %w", docID, err)
	}

	return tx.Commit()
}

// DeleteAll deletes all chunks and documents (for testing/reset)
func (s *Store) DeleteAll() error {
	if _, err := s.db.Exec("DELETE FROM chunks"); err != nil {
		return err
	}
	_, err := s.db.Exec("DELETE FROM documents")
	return err
}

// GetDocument retrieves a document by ID
func (s *Store) GetDocument(ctx context.Context, id string) (*Document, error) {
	var doc Document
	var sectionsJSON, metadataJSON string

	err := s.db.QueryRowContext(
		ctx,
		`SELECT id, content, sections, metadata, source FROM documents WHERE id = ?`, id,
	).Scan(&doc.ID, &doc.Content, &sectionsJSON, &metadataJSON, &doc.Source)

	if err != nil {
		return nil, err
	}

	doc.Metadata = UnmarshalMetadata([]byte(metadataJSON))
	if sectionsJSON != "" {
		json.Unmarshal([]byte(sectionsJSON), &doc.Sections)
	}

	return &doc, nil
}

// ListDocumentTitlesByTags returns document titles filtered by tags (OR logic).
// If tags is empty or nil, returns all documents (no filter).
func (s *Store) ListDocumentTitlesByTags(ctx context.Context, tags []string) ([]DocumentTitle, error) {
	var query string
	var args []any

	if len(tags) > 0 {
		conditions := make([]string, len(tags))
		args = make([]any, len(tags))
		for i, tag := range tags {
			conditions[i] = `EXISTS (
				SELECT 1 FROM json_each(json_extract(metadata, '$.tags'))
				WHERE LOWER(json_each.value) = LOWER(?)
			)`
			args[i] = tag
		}
		whereClause := strings.Join(conditions, " OR ")
		query = fmt.Sprintf("SELECT id, source, metadata FROM documents WHERE %s ORDER BY source", whereClause)
	} else {
		query = "SELECT id, source, metadata FROM documents ORDER BY source"
	}

	var rows *sql.Rows
	var err error
	if len(args) > 0 {
		rows, err = s.db.QueryContext(ctx, query, args...)
	} else {
		rows, err = s.db.Query(query)
	}
	if err != nil {
		return nil, fmt.Errorf("failed to query documents: %w", err)
	}
	defer rows.Close()

	var titles []DocumentTitle
	for rows.Next() {
		var t DocumentTitle
		var metadataJSON string
		if err := rows.Scan(&t.ID, &t.Source, &metadataJSON); err != nil {
			return nil, fmt.Errorf("failed to scan document row: %w", err)
		}
		if metadataJSON != "" {
			var m DocMetadata
			if err := json.Unmarshal([]byte(metadataJSON), &m); err == nil {
				t.Metadata = &m
			}
		}
		titles = append(titles, t)
	}
	return titles, rows.Err()
}

// ListAllTags returns all unique tags from document metadata, sorted alphabetically.
func (s *Store) ListAllTags(ctx context.Context) ([]string, error) {
	rows, err := s.db.QueryContext(
		ctx,
		"SELECT metadata FROM documents WHERE metadata != '{}' AND metadata != 'null' AND metadata != ''",
	)
	if err != nil {
		return nil, fmt.Errorf("failed to query metadata: %w", err)
	}
	defer rows.Close()

	tagSet := make(map[string]bool)
	for rows.Next() {
		var metadataJSON string
		if err := rows.Scan(&metadataJSON); err != nil {
			continue
		}
		var m DocMetadata
		if err := json.Unmarshal([]byte(metadataJSON), &m); err != nil {
			continue
		}
		for _, tag := range m.Tags {
			tagSet[strings.ToLower(tag)] = true
		}
	}

	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("error scanning metadata rows: %w", err)
	}

	tags := make([]string, 0, len(tagSet))
	for tag := range tagSet {
		tags = append(tags, tag)
	}
	sort.Strings(tags)
	return tags, nil
}

// Close closes the database connection.
// Note: In WAL mode, a checkpoint may be performed automatically.
func (s *Store) Close() error {
	// Optional: Checkpoint WAL file before closing to minimize database file size
	// This ensures all changes are written to the main database file
	_, err := s.db.Exec("PRAGMA wal_checkpoint(PASSIVE)")
	if err != nil {
		// Log but don't fail on checkpoint error
	}
	return s.db.Close()
}
