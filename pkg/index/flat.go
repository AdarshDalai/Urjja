// Package index provides high-performance vector indexing algorithms
// optimized for similarity search and nearest neighbor retrieval.
package index

import (
	"container/heap"
	"errors"
	"fmt"
	"runtime"
	"sync"

	"github.com/adarshkumardalai/urjja/pkg/vector"
)

var (
	ErrIndexNotBuilt = errors.New("index not built")
	ErrInvalidK      = errors.New("k must be positive")
	ErrEmptyIndex    = errors.New("index is empty")
)

// SearchResults is a slice of search results that can be sorted.
type SearchResults []SearchResult

// Len implements sort.Interface
func (r SearchResults) Len() int { return len(r) }

// Less implements sort.Interface (for max-heap: larger distances first for top-K search)
func (r SearchResults) Less(i, j int) bool { return r[i].Distance > r[j].Distance }

// Swap implements sort.Interface
func (r SearchResults) Swap(i, j int) { r[i], r[j] = r[j], r[i] }

// Push implements heap.Interface
func (r *SearchResults) Push(x interface{}) {
	*r = append(*r, x.(SearchResult))
}

// Pop implements heap.Interface
func (r *SearchResults) Pop() interface{} {
	old := *r
	n := len(old)
	item := old[n-1]
	*r = old[0 : n-1]
	return item
}

// VectorIndex defines the interface for all vector index implementations.
type VectorIndex interface {
	// Add inserts a vector with given ID into the index
	Add(id uint64, vec vector.Vector) error

	// Search finds the k nearest neighbors to the query vector
	Search(query vector.Vector, k int) (SearchResults, error)

	// Remove deletes a vector from the index
	Remove(id uint64) error

	// Size returns the number of vectors in the index
	Size() int

	// Build optimizes the index structure (if applicable)
	Build() error
}

// IndexConfig holds configuration for index creation.

// FlatIndex implements a brute-force linear search index.
// While O(n) for search, it's useful for small datasets and as a baseline.
type FlatIndex struct {
	config  IndexConfig
	vectors map[uint64]vector.Vector
	ops     *vector.VectorOps
	mu      sync.RWMutex
}

// NewFlatIndex creates a new flat (brute-force) index.
func NewFlatIndex(config IndexConfig) *FlatIndex {
	return &FlatIndex{
		config:  config,
		vectors: make(map[uint64]vector.Vector),
		ops:     vector.NewVectorOps(),
	}
}

// Add inserts a vector into the flat index.
func (f *FlatIndex) Add(id uint64, vec vector.Vector) error {
	f.mu.Lock()
	defer f.mu.Unlock()

	// Store a copy of the vector to avoid external modifications
	vecCopy := make(vector.Vector, len(vec))
	copy(vecCopy, vec)

	f.vectors[id] = vecCopy
	return nil
}

// Search performs linear search to find k nearest neighbors.
func (f *FlatIndex) Search(query vector.Vector, k int) (SearchResults, error) {
	if k <= 0 {
		return nil, ErrInvalidK
	}

	f.mu.RLock()
	defer f.mu.RUnlock()

	if len(f.vectors) == 0 {
		return nil, ErrEmptyIndex
	}

	// Use a max-heap to maintain top-k results efficiently
	results := make(SearchResults, 0, k)

	for id, vec := range f.vectors {
		distance, err := f.computeDistance(query, vec)
		if err != nil {
			return nil, fmt.Errorf("distance computation failed: %w", err)
		}

		if len(results) < k {
			// Heap not full, just add
			heap.Push(&results, SearchResult{ID: id, Distance: distance})
		} else if distance < results[0].Distance {
			// Found a better result, replace the worst one
			results[0] = SearchResult{ID: id, Distance: distance}
			heap.Fix(&results, 0)
		}
	}

	// Convert max-heap to sorted slice (best results first)
	sortedResults := make(SearchResults, len(results))
	for i := len(results) - 1; i >= 0; i-- {
		sortedResults[i] = heap.Pop(&results).(SearchResult)
	}

	return sortedResults, nil
}

// Remove deletes a vector from the flat index.
func (f *FlatIndex) Remove(id uint64) error {
	f.mu.Lock()
	defer f.mu.Unlock()

	delete(f.vectors, id)
	return nil
}

// Size returns the number of vectors in the index.
func (f *FlatIndex) Size() int {
	f.mu.RLock()
	defer f.mu.RUnlock()
	return len(f.vectors)
}

// Build is a no-op for flat index since it doesn't need building.
func (f *FlatIndex) Build() error {
	return nil // Flat index doesn't need building
}

// computeDistance calculates distance between two vectors using the configured metric.
func (f *FlatIndex) computeDistance(a, b vector.Vector) (float32, error) {
	switch f.config.Distance {
	case vector.EuclideanDistance:
		return f.ops.EuclideanDistance(a, b)
	case vector.CosineDistance:
		return f.ops.CosineDistance(a, b)
	case vector.DotProductDistance:
		result, err := f.ops.DotProduct(a, b)
		if err != nil {
			return 0, err
		}
		return -result, nil // Negative for minimum distance
	case vector.ManhattanDistance:
		return f.manhattanDistance(a, b), nil
	default:
		return f.ops.EuclideanDistance(a, b) // Default fallback
	}
}

// manhattanDistance computes L1 distance (not optimized with SIMD yet).
func (f *FlatIndex) manhattanDistance(a, b vector.Vector) float32 {
	if len(a) != len(b) {
		panic("vectors must have the same dimension")
	}

	var sum float32
	for i := 0; i < len(a); i++ {
		diff := a[i] - b[i]
		if diff < 0 {
			diff = -diff
		}
		sum += diff
	}
	return sum
}

// BatchSearch performs multiple searches concurrently with controlled concurrency.
// This version limits the number of concurrent goroutines to prevent resource exhaustion.
func (f *FlatIndex) BatchSearch(queries []vector.Vector, k int) ([]SearchResults, error) {
	if k <= 0 {
		return nil, ErrInvalidK
	}

	if len(queries) == 0 {
		return []SearchResults{}, nil
	}

	results := make([]SearchResults, len(queries))
	errors := make([]error, len(queries))

	// Controlled concurrency - use up to NumCPU goroutines, but cap at 16
	maxWorkers := runtime.NumCPU()
	if maxWorkers > 16 {
		maxWorkers = 16
	}
	if maxWorkers < 1 {
		maxWorkers = 1
	}

	// Use a semaphore to control concurrency
	sem := make(chan struct{}, maxWorkers)

	var wg sync.WaitGroup
	for i, query := range queries {
		wg.Add(1)

		// Acquire semaphore before starting goroutine
		sem <- struct{}{}

		go func(idx int, q vector.Vector) {
			defer func() {
				<-sem // Release semaphore
				wg.Done()
			}()

			result, err := f.Search(q, k)
			if err != nil {
				errors[idx] = err
				results[idx] = nil
			} else {
				results[idx] = result
			}
		}(i, query)
	}

	wg.Wait()

	// Check if we had any errors and return the first one found
	for i, err := range errors {
		if err != nil {
			return nil, fmt.Errorf("batch search failed for query %d: %w", i, err)
		}
	}

	return results, nil
}

// GetVector retrieves a vector by ID (useful for debugging and validation).
func (f *FlatIndex) GetVector(id uint64) (vector.Vector, bool) {
	f.mu.RLock()
	defer f.mu.RUnlock()

	vec, exists := f.vectors[id]
	if !exists {
		return nil, false
	}

	// Return a copy to prevent external modification
	result := make(vector.Vector, len(vec))
	copy(result, vec)
	return result, true
}

// Stats returns statistics about the index.
type IndexStats struct {
	VectorCount int
	Dimension   int
	MemoryUsage int64 // Approximate memory usage in bytes
}

// Stats returns statistics about the flat index.
func (f *FlatIndex) Stats() IndexStats {
	f.mu.RLock()
	defer f.mu.RUnlock()

	var dimension int
	var memoryUsage int64

	if len(f.vectors) > 0 {
		// Get dimension from first vector
		for _, vec := range f.vectors {
			dimension = len(vec)
			break
		}

		// Approximate memory usage
		memoryUsage = int64(len(f.vectors)) * (8 + int64(dimension)*4) // 8 bytes for ID, 4 bytes per float32
	}

	return IndexStats{
		VectorCount: len(f.vectors),
		Dimension:   dimension,
		MemoryUsage: memoryUsage,
	}
}

// Clear removes all vectors from the index.
func (f *FlatIndex) Clear() {
	f.mu.Lock()
	defer f.mu.Unlock()

	f.vectors = make(map[uint64]vector.Vector)
}

// Iterator allows iteration over all vectors in the index.
type Iterator struct {
	index *FlatIndex
	ids   []uint64
	pos   int
	mu    sync.RWMutex
}

// NewIterator creates an iterator for the flat index.
func (f *FlatIndex) NewIterator() *Iterator {
	f.mu.RLock()
	defer f.mu.RUnlock()

	ids := make([]uint64, 0, len(f.vectors))
	for id := range f.vectors {
		ids = append(ids, id)
	}

	return &Iterator{
		index: f,
		ids:   ids,
		pos:   0,
	}
}

// Next returns the next vector and its ID, or false if iteration is complete.
func (it *Iterator) Next() (uint64, vector.Vector, bool) {
	it.mu.Lock()
	defer it.mu.Unlock()

	if it.pos >= len(it.ids) {
		return 0, nil, false
	}

	id := it.ids[it.pos]
	it.pos++

	vec, exists := it.index.GetVector(id)
	if !exists {
		// Vector was deleted during iteration, skip
		return it.Next()
	}

	return id, vec, true
}

// Reset resets the iterator to the beginning.
func (it *Iterator) Reset() {
	it.mu.Lock()
	defer it.mu.Unlock()
	it.pos = 0
}

// GetConfig returns the configuration of the flat index.
func (f *FlatIndex) GetConfig() IndexConfig {
	f.mu.RLock()
	defer f.mu.RUnlock()
	return f.config
}
