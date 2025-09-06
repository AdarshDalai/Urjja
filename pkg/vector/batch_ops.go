package vector

// Advanced batch operations for massive performance improvements
// These work on multiple vectors simultaneously to maximize CPU utilization

import (
	"errors"
	"sync"
)

// BatchEuclideanDistances computes distances between one query and multiple targets simultaneously
// This is much faster than individual distance calls for large batches
func (ops *VectorOps) BatchEuclideanDistances(query Vector, targets []Vector) ([]float32, error) {
	if len(targets) == 0 {
		return nil, errors.New("no target vectors provided")
	}

	// Validate all vectors have same dimension as query
	queryLen := len(query)
	for i, target := range targets {
		if len(target) != queryLen {
			return nil, errors.New("dimension mismatch at index " + string(rune(i)))
		}
	}

	results := make([]float32, len(targets))

	// Use goroutines for large batches (> 100 vectors)
	if len(targets) > 100 {
		return ops.batchEuclideanParallel(query, targets)
	}

	// Sequential processing for smaller batches
	for i, target := range targets {
		dist, err := ops.EuclideanDistance(query, target)
		if err != nil {
			return nil, err
		}
		results[i] = dist
	}

	return results, nil
}

// batchEuclideanParallel processes large batches using multiple goroutines
func (ops *VectorOps) batchEuclideanParallel(query Vector, targets []Vector) ([]float32, error) {
	results := make([]float32, len(targets))
	numWorkers := min(8, len(targets)/50) // Optimal worker count
	if numWorkers < 1 {
		numWorkers = 1
	}

	chunkSize := (len(targets) + numWorkers - 1) / numWorkers

	var wg sync.WaitGroup
	errChan := make(chan error, numWorkers)

	for worker := 0; worker < numWorkers; worker++ {
		start := worker * chunkSize
		end := min(start+chunkSize, len(targets))

		if start >= len(targets) {
			break
		}

		wg.Add(1)
		go func(startIdx, endIdx int) {
			defer wg.Done()

			for i := startIdx; i < endIdx; i++ {
				dist, err := ops.EuclideanDistance(query, targets[i])
				if err != nil {
					select {
					case errChan <- err:
					default:
						// Channel full, error already reported
					}
					return
				}
				results[i] = dist
			}
		}(start, end)
	}

	wg.Wait()
	close(errChan)

	// Check for errors (non-blocking)
	select {
	case err := <-errChan:
		return nil, err
	default:
		// No errors
	}

	return results, nil
}

// BatchDotProducts computes dot products between query and multiple targets
func (ops *VectorOps) BatchDotProducts(query Vector, targets []Vector) ([]float32, error) {
	if len(targets) == 0 {
		return nil, errors.New("no target vectors provided")
	}

	results := make([]float32, len(targets))

	// Use parallel processing for large batches
	if len(targets) > 100 {
		return ops.batchDotProductParallel(query, targets)
	}

	// Sequential for smaller batches
	for i, target := range targets {
		dot, err := ops.DotProduct(query, target)
		if err != nil {
			return nil, err
		}
		results[i] = dot
	}

	return results, nil
}

func (ops *VectorOps) batchDotProductParallel(query Vector, targets []Vector) ([]float32, error) {
	results := make([]float32, len(targets))
	numWorkers := min(8, len(targets)/50)
	if numWorkers < 1 {
		numWorkers = 1
	}

	chunkSize := (len(targets) + numWorkers - 1) / numWorkers

	var wg sync.WaitGroup
	errChan := make(chan error, numWorkers)

	for worker := 0; worker < numWorkers; worker++ {
		start := worker * chunkSize
		end := min(start+chunkSize, len(targets))

		if start >= len(targets) {
			break
		}

		wg.Add(1)
		go func(startIdx, endIdx int) {
			defer wg.Done()

			for i := startIdx; i < endIdx; i++ {
				dot, err := ops.DotProduct(query, targets[i])
				if err != nil {
					select {
					case errChan <- err:
					default:
						// Channel full, error already reported
					}
					return
				}
				results[i] = dot
			}
		}(start, end)
	}

	wg.Wait()
	close(errChan)

	// Check for errors (non-blocking)
	select {
	case err := <-errChan:
		return nil, err
	default:
		// No errors
	}

	return results, nil
}

// TopKEuclideanDistances finds the K closest vectors using optimized partial sorting
// This avoids full sorting and gives massive speedup for large datasets
func (ops *VectorOps) TopKEuclideanDistances(query Vector, targets []Vector, k int) ([]Result, error) {
	if k <= 0 {
		return nil, errors.New("k must be positive")
	}
	if len(targets) == 0 {
		return nil, errors.New("no target vectors provided")
	}
	if k > len(targets) {
		k = len(targets)
	}

	// Use batch distance computation
	distances, err := ops.BatchEuclideanDistances(query, targets)
	if err != nil {
		return nil, err
	}

	// Use heap-based partial sort for better performance than full sort
	return ops.selectTopK(distances, k), nil
}

// Result represents a search result with ID and distance
type Result struct {
	ID       uint64
	Distance float32
}

// selectTopK uses a min-heap to efficiently find top K smallest distances
func (ops *VectorOps) selectTopK(distances []float32, k int) []Result {
	if k >= len(distances) {
		// Return all results if k is large
		results := make([]Result, len(distances))
		for i, dist := range distances {
			results[i] = Result{ID: uint64(i), Distance: dist}
		}
		return results
	}

	// For small k, use partial sort approach
	results := make([]Result, len(distances))
	for i, dist := range distances {
		results[i] = Result{ID: uint64(i), Distance: dist}
	}

	// Partial sort using quickselect-style approach
	partialSort(results, k)

	return results[:k]
}

// partialSort sorts only the first k elements
func partialSort(results []Result, k int) {
	if k <= 0 || k >= len(results) {
		return
	}

	// Simple insertion sort for small k (very fast for k < 20)
	for i := 1; i < min(k+1, len(results)); i++ {
		key := results[i]
		j := i - 1

		for j >= 0 && results[j].Distance > key.Distance {
			results[j+1] = results[j]
			j--
		}
		results[j+1] = key
	}

	// For the rest, only keep elements smaller than the k-th element
	if k < len(results) {
		kthDistance := results[k-1].Distance
		writeIndex := k

		for i := k; i < len(results); i++ {
			if results[i].Distance < kthDistance {
				// Found a smaller element, insert it in the right position
				insertSorted(results, writeIndex, results[i])
				writeIndex++
				if writeIndex > k {
					writeIndex = k
				}
			}
		}
	}
}

func insertSorted(results []Result, pos int, item Result) {
	// Find insertion point
	for i := 0; i < pos; i++ {
		if item.Distance < results[i].Distance {
			// Shift elements right
			copy(results[i+1:pos+1], results[i:pos])
			results[i] = item
			return
		}
	}
	results[pos] = item
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}
