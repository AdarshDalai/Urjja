// Package query provides AI-powered query processing and semantic search capabilities
// for Urjja's vector search engine.
package query

import (
	"context"
	"fmt"
	"runtime"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/adarshkumardalai/urjja/pkg/concurrency"
	"github.com/adarshkumardalai/urjja/pkg/index"
	"github.com/adarshkumardalai/urjja/pkg/neural"
	"github.com/adarshkumardalai/urjja/pkg/vector"
)

// SearchEngine provides AI-powered semantic search capabilities
type SearchEngine struct {
	// Core components
	index    index.VectorIndex
	embedder neural.EmbeddingProvider

	// Configuration
	config SearchConfig

	// Caching and optimization
	cache      *QueryCache
	workerPool *concurrency.WorkerPool
}

// SearchConfig holds configuration for the search engine
type SearchConfig struct {
	// Search parameters
	DefaultK      int           // Default number of results
	MaxK          int           // Maximum allowed K
	SearchTimeout time.Duration // Query timeout

	// AI-specific settings
	EmbeddingTimeout time.Duration // Embedding generation timeout
	BatchSize        int           // Batch size for embedding generation

	// Performance settings
	CacheSize   int  // Query cache size
	EnableCache bool // Enable query caching
}

// DefaultSearchConfig returns sensible defaults
func DefaultSearchConfig() SearchConfig {
	return SearchConfig{
		DefaultK:         10,
		MaxK:             100,
		SearchTimeout:    10 * time.Second,
		EmbeddingTimeout: 30 * time.Second,
		BatchSize:        100,
		CacheSize:        1000,
		EnableCache:      true,
	}
}

// SearchResult represents a search result with metadata
type SearchResult struct {
	ID          uint64                 `json:"id"`
	Score       float32                `json:"score"`
	Distance    float32                `json:"distance"`
	Metadata    map[string]interface{} `json:"metadata,omitempty"`
	Content     interface{}            `json:"content,omitempty"`
	Explanation string                 `json:"explanation,omitempty"`
}

// SearchResponse contains search results and metadata
type SearchResponse struct {
	Results    []SearchResult         `json:"results"`
	Query      string                 `json:"query"`
	QueryTime  time.Duration          `json:"query_time"`
	ResultSize int                    `json:"result_size"`
	Metadata   map[string]interface{} `json:"metadata,omitempty"`
}

// QueryCache provides caching for frequent queries
type QueryCache struct {
	cache   map[string]*CacheEntry
	mu      sync.RWMutex
	maxSize int
}

// CacheEntry represents a cached query result
type CacheEntry struct {
	embedding vector.Vector
	timestamp time.Time
	hits      int
}

// NewSearchEngine creates a new AI-powered search engine
func NewSearchEngine(index index.VectorIndex, embedder neural.EmbeddingProvider, config SearchConfig) *SearchEngine {
	engine := &SearchEngine{
		index:      index,
		embedder:   embedder,
		config:     config,
		workerPool: concurrency.NewWorkerPool(runtime.NumCPU() * 2), // Allow more workers for I/O bound embedding
	}

	if config.EnableCache {
		engine.cache = &QueryCache{
			cache:   make(map[string]*CacheEntry),
			maxSize: config.CacheSize,
		}
	}

	return engine
}

// Close releases resources used by the SearchEngine
func (se *SearchEngine) Close() {
	if se.workerPool != nil {
		se.workerPool.Stop()
	}
}

// Search performs semantic search using AI embeddings
func (se *SearchEngine) Search(ctx context.Context, query string, options *SearchOptions) (*SearchResponse, error) {
	startTime := time.Now()

	// Validate input
	if strings.TrimSpace(query) == "" {
		return nil, fmt.Errorf("query cannot be empty")
	}

	// Apply timeout
	if se.config.SearchTimeout > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, se.config.SearchTimeout)
		defer cancel()
	}

	// Parse options
	if options == nil {
		options = &SearchOptions{}
	}
	options.applyDefaults(se.config)

	// Generate query embedding (with caching)
	queryEmbedding, err := se.getQueryEmbedding(ctx, query)
	if err != nil {
		return nil, fmt.Errorf("failed to generate query embedding: %w", err)
	}

	// Perform vector search
	results, err := se.index.Search(queryEmbedding, options.K)
	if err != nil {
		return nil, fmt.Errorf("vector search failed: %w", err)
	}

	// Convert to search results
	searchResults := make([]SearchResult, len(results))
	for i, result := range results {
		searchResults[i] = SearchResult{
			ID:       result.ID,
			Distance: result.Distance,
			Score:    1.0 / (1.0 + result.Distance), // Convert distance to similarity score
		}
	}

	// Apply post-processing filters
	if options.Filter != nil {
		searchResults = se.applyFilters(searchResults, options.Filter)
	}

	// Apply ranking modifications
	if options.RankingBoosts != nil {
		searchResults = se.applyRankingBoosts(searchResults, options.RankingBoosts)
	}

	return &SearchResponse{
		Results:    searchResults,
		Query:      query,
		QueryTime:  time.Since(startTime),
		ResultSize: len(searchResults),
	}, nil
}

// SearchOptions provides advanced search configuration
type SearchOptions struct {
	K               int                    // Number of results
	Filter          map[string]interface{} // Metadata filters
	RankingBoosts   map[string]float32     // Ranking boost factors
	IncludeMetadata bool                   // Include metadata in results
	IncludeContent  bool                   // Include original content
	ExplainScoring  bool                   // Include scoring explanation
}

// applyDefaults applies default values to search options
func (opts *SearchOptions) applyDefaults(config SearchConfig) {
	if opts.K <= 0 {
		opts.K = config.DefaultK
	}
	if opts.K > config.MaxK {
		opts.K = config.MaxK
	}
}

// getQueryEmbedding gets or generates embedding for query with caching
func (se *SearchEngine) getQueryEmbedding(ctx context.Context, query string) (vector.Vector, error) {
	// Check cache if enabled
	if se.cache != nil {
		if embedding := se.cache.Get(query); embedding != nil {
			return embedding, nil
		}
	}

	// Generate new embedding
	embeddingCtx := ctx
	if se.config.EmbeddingTimeout > 0 {
		var cancel context.CancelFunc
		embeddingCtx, cancel = context.WithTimeout(ctx, se.config.EmbeddingTimeout)
		defer cancel()
	}

	embedding, err := se.embedder.EmbedSingle(embeddingCtx, query)
	if err != nil {
		return nil, err
	}

	// Cache the result
	if se.cache != nil {
		se.cache.Put(query, embedding)
	}

	return embedding, nil
}

// applyFilters applies metadata filters to search results
func (se *SearchEngine) applyFilters(results []SearchResult, filters map[string]interface{}) []SearchResult {
	if len(filters) == 0 {
		return results
	}

	filtered := make([]SearchResult, 0, len(results))
	for _, result := range results {
		if se.matchesFilters(result, filters) {
			filtered = append(filtered, result)
		}
	}

	return filtered
}

// matchesFilters checks if a result matches the given filters
func (se *SearchEngine) matchesFilters(result SearchResult, filters map[string]interface{}) bool {
	// TODO: Implement sophisticated filtering logic
	// This is a simplified implementation
	for key, value := range filters {
		if metaValue, exists := result.Metadata[key]; !exists || metaValue != value {
			return false
		}
	}
	return true
}

// applyRankingBoosts applies ranking modifications to search results
func (se *SearchEngine) applyRankingBoosts(results []SearchResult, boosts map[string]float32) []SearchResult {
	if len(boosts) == 0 {
		return results
	}

	// Apply boosts and re-sort
	for i := range results {
		for field, boost := range boosts {
			if value, exists := results[i].Metadata[field]; exists {
				// Simple boost application - multiply score by boost factor
				if stringValue, ok := value.(string); ok && stringValue != "" {
					results[i].Score *= boost
				}
			}
		}
	}

	// Re-sort by score (descending)
	sort.Slice(results, func(i, j int) bool {
		return results[i].Score > results[j].Score
	})

	return results
}

// BatchSearch performs search for multiple queries efficiently
func (se *SearchEngine) BatchSearch(ctx context.Context, queries []string, options *SearchOptions) ([]*SearchResponse, error) {
	if len(queries) == 0 {
		return nil, fmt.Errorf("no queries provided")
	}

	responses := make([]*SearchResponse, len(queries))
	errors := make([]error, len(queries))

	var wg sync.WaitGroup
	wg.Add(len(queries))

	for i, query := range queries {
		// Capture loop variables
		idx := i
		q := query

		se.workerPool.Submit(func() {
			defer wg.Done()

			// Process individual search
			// Note: We don't need ad-hoc semaphore here as WorkerPool limits concurrency
			response, err := se.Search(ctx, q, options)
			responses[idx] = response
			errors[idx] = err
		})
	}

	wg.Wait()

	// Check for errors
	for i, err := range errors {
		if err != nil {
			return nil, fmt.Errorf("query %d failed: %w", i, err)
		}
	}

	return responses, nil
}

// SearchWithEmbedding performs vector search with a pre-computed embedding
func (se *SearchEngine) SearchWithEmbedding(ctx context.Context, embedding vector.Vector, k int) (*SearchResponse, error) {
	startTime := time.Now()

	if k <= 0 {
		k = se.config.DefaultK
	}
	if k > se.config.MaxK {
		k = se.config.MaxK
	}

	// Perform vector search
	results, err := se.index.Search(embedding, k)
	if err != nil {
		return nil, fmt.Errorf("vector search failed: %w", err)
	}

	// Convert to search results
	searchResults := make([]SearchResult, len(results))
	for i, result := range results {
		searchResults[i] = SearchResult{
			ID:       result.ID,
			Distance: result.Distance,
			Score:    1.0 / (1.0 + result.Distance), // Convert distance to similarity score
		}
	}

	return &SearchResponse{
		Results:    searchResults,
		Query:      "[embedding search]",
		QueryTime:  time.Since(startTime),
		ResultSize: len(searchResults),
	}, nil
}

// QueryCache methods

// Get retrieves a cached embedding
func (qc *QueryCache) Get(query string) vector.Vector {
	qc.mu.RLock()
	defer qc.mu.RUnlock()

	if entry, exists := qc.cache[query]; exists {
		entry.hits++
		return entry.embedding
	}

	return nil
}

// Put stores an embedding in the cache
func (qc *QueryCache) Put(query string, embedding vector.Vector) {
	qc.mu.Lock()
	defer qc.mu.Unlock()

	// Evict oldest entry if cache is full
	if len(qc.cache) >= qc.maxSize {
		qc.evictOldest()
	}

	qc.cache[query] = &CacheEntry{
		embedding: embedding,
		timestamp: time.Now(),
		hits:      1,
	}
}

// evictOldest removes the oldest cache entry
func (qc *QueryCache) evictOldest() {
	var oldestKey string
	var oldestTime time.Time

	for key, entry := range qc.cache {
		if oldestKey == "" || entry.timestamp.Before(oldestTime) {
			oldestKey = key
			oldestTime = entry.timestamp
		}
	}

	if oldestKey != "" {
		delete(qc.cache, oldestKey)
	}
}

// GetStats returns cache statistics
func (qc *QueryCache) GetStats() map[string]interface{} {
	qc.mu.RLock()
	defer qc.mu.RUnlock()

	totalHits := 0
	for _, entry := range qc.cache {
		totalHits += entry.hits
	}

	return map[string]interface{}{
		"size":       len(qc.cache),
		"max_size":   qc.maxSize,
		"total_hits": totalHits,
	}
}
