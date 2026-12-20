// orcollm - Go LLM orchestration library for OpenAI-compatible APIs.
// Copyright (c) 2026 Carlo Seghi (https://github.com/acs48)
// SPDX-License-Identifier: MIT
// Project: https://github.com/acs48/orcollm
// Licensed under the MIT License; see the LICENSE file for details.

package orpc

import (
	"context"
	"fmt"
	"net/http"
	"strings"
	"time"

	"github.com/acs48/logutil"
)

const logSign = "orpc"

// Server is a minimal HTTP server host that manages lifecycle
// (start, shutdown, health) and provides a shared *http.ServeMux
// for multiple services to register their routes on a single port.
type Server struct {
	addr   string
	mux    *http.ServeMux
	server *http.Server
	cors   bool
}

// New creates a new composite server listening on the given address.
func New(addr string) *Server {
	return &Server{
		addr: addr,
		mux:  http.NewServeMux(),
		cors: true,
	}
}

// Mux returns the shared *http.ServeMux so that services can
// register their routes.
func (s *Server) Mux() *http.ServeMux {
	return s.mux
}

// SetCORS enables or disables the CORS middleware (enabled by default).
func (s *Server) SetCORS(enabled bool) {
	s.cors = enabled
}

// HandleStatic registers a static file server on the given path prefix,
// serving files from the specified filesystem directory.
// For example, HandleStatic("/ui", "./wasm") serves ./wasm/index.html at /ui/
// Requests to the prefix root (e.g. /ui) are automatically redirected to /ui/
func (s *Server) HandleStatic(prefix, dir string) {
	fs := http.Dir(dir)

	// Ensure prefix ends with / for the ServeMux pattern.
	// In Go's ServeMux, a pattern with trailing slash is a prefix match,
	// while a pattern without is an exact match. We need prefix matching.
	prefixSlash := prefix
	if !strings.HasSuffix(prefixSlash, "/") {
		prefixSlash += "/"
	}

	// Normalize: also ensure the bare prefix (no slash) redirects to prefixSlash
	barePrefix := strings.TrimSuffix(prefixSlash, "/")

	logutil.Info(logSign, "orpc: registering static handler %s -> %s", prefixSlash, dir)

	// Handle bare prefix (e.g. /ui) -> redirect to /ui/
	s.mux.HandleFunc(barePrefix, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == barePrefix {
			logutil.Debug(logSign, "static: redirecting %s -> %s", r.URL.Path, prefixSlash)
			http.Redirect(w, r, prefixSlash, http.StatusMovedPermanently)
			return
		}
	})

	// Handle prefixSlash (e.g. /ui/) and all subpaths -> serve static files
	s.mux.Handle(prefixSlash, http.StripPrefix(prefixSlash, http.FileServer(fs)))
	/*s.mux.HandleFunc(prefixSlash, func(w http.ResponseWriter, r *http.Request) {
		// Strip the prefix from the path for FileServer
		// e.g. /ui/index.html -> /index.html
		r.URL.Path = strings.TrimPrefix(r.URL.Path, barePrefix)
		http.FileServer(fs).ServeHTTP(w, r)
	})*/
}

// WaitForReady blocks until the server is accepting connections or timeout expires.
// addr is the listening address passed to Start (e.g., "localhost:9090").
// Returns true if the server is ready, false if timeout was reached.
func (s *Server) WaitForReady(timeout time.Duration, addr string) bool {
	deadline := time.Now().Add(timeout)
	interval := 50 * time.Millisecond

	for time.Now().Before(deadline) {
		url := "http://" + addr + "/health"
		resp, err := http.Get(url)
		if err == nil {
			resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				return true
			}
		}
		time.Sleep(interval)
	}
	return false
}

// Start begins listening on the configured address.
// Call ctx.Done() to gracefully shut down the server.
func (s *Server) Start(ctx context.Context) error {
	// Always register a global health endpoint
	s.mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		fmt.Fprint(w, `{"status":"ok"}`)
	})

	var handler http.Handler = s.mux
	if s.cors {
		handler = s.corsWrapper(s.mux)
	}

	s.server = &http.Server{
		Addr:    s.addr,
		Handler: handler,
	}

	errCh := make(chan error, 1)
	go func() {
		logutil.Info(logSign, "orpc: starting server on %s", s.addr)
		if err := s.server.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			errCh <- err
		}
	}()

	select {
	case <-ctx.Done():
		logutil.Info(logSign, "orpc: shutdown requested")
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		if err := s.server.Shutdown(shutdownCtx); err != nil {
			return fmt.Errorf("orpc: server shutdown error: %w", err)
		}
		return nil
	case err := <-errCh:
		return fmt.Errorf("orpc: server error: %w", err)
	}
}

// ---- Internal Helpers ----

func (s *Server) corsWrapper(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Access-Control-Allow-Origin", "*")
		w.Header().Set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
		w.Header().Set("Access-Control-Allow-Headers", "Content-Type")

		if r.Method == http.MethodOptions {
			w.WriteHeader(http.StatusOK)
			return
		}

		next.ServeHTTP(w, r)
	})
}
